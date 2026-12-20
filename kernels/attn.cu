// Cosine attention with the vendor bit-affine soft-max for the wider stages.
//   attn_win  : 8x8 window attention, NH heads of 32 dims, q/k/v read from a [H][W][3C] tensor
//   gkv_prep  : global attention, normalised keys / values of every head into packed B fragments
//   gattn     : global attention over N tokens, 32 heads, logits capped at +-3
//
// Optimized for Volta (sm_70):
//   - attn_win: 4-way interleaved accumulators for both Q@K^T and P@V, 4 KB shared memory reuse
//     (sk then sv), in-place FP16x2 soft-max + E4M3 quantization directly in p[4].
//   - gkv_prep: warp-contiguous token mapping per head for coalesced KT/V global writes.
//   - gattn: 4-way interleaved Pass 1 and 2-way interleaved Pass 2 with FP16x2 global_weight_pair
//     and e4m3_pos_pair, 4 warps/block.
#include "common.cuh"

#ifndef NH
#define NH 2
#endif
#define CH (32 * NH)

// ------------------------------------------------------------------------------------------------
// Window attention.  One block = one (window, head) = 64 threads with 4 KB of shared memory
// (sk and sv reuse the same 4 KB sequentially); the head is the grid's z dimension.
//   qkv[H][W][3*CH] -> att[H][W][CH] (published), bias[NH][64][64] pre-biased affine,
//   q_scale[NH] = attn_scale * SOFTMAX_SCALE
extern "C" __global__ void attn_win(const half* __restrict__ qkv, half* __restrict__ att,
                                    const half* __restrict__ bias, const float* __restrict__ q_scale,
                                    int H, int W, int oy0, int ox0)
{
    extern __shared__ __align__(16) half smem[];  // 16 * 128 halves = 4096 bytes (reused for sk then sv)
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int role = (lane & 3) + 4 * (lane >> 4);
    const int gy = (int)blockIdx.y * 8 + oy0 + (t >> 3);
    const int gx = (int)blockIdx.x * 8 + ox0 + (t & 7);
    const bool valid = gy >= 0 && gy < H && gx >= 0 && gx < W;
    const size_t pix = valid ? (size_t)gy * W + gx : 0;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const int h = (int)blockIdx.z;
    const half* src = qkv + pix * (3 * CH);

    FragB b;
    FragC acc[4];

    // 1. Load & normalize K -> smem (sk)
    {
        const uint4* pk = reinterpret_cast<const uint4*>(src + CH + h * 32);
        uint4 k4[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) k4[i] = valid ? pk[i] : zero4;
        const unsigned* ku = reinterpret_cast<const unsigned*>(k4);
        float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 f0 = __half22float2(u32_h2(ku[i * 4 + 0]));
            float2 f1 = __half22float2(u32_h2(ku[i * 4 + 1]));
            float2 f2 = __half22float2(u32_h2(ku[i * 4 + 2]));
            float2 f3 = __half22float2(u32_h2(ku[i * 4 + 3]));
            ks0 = fmaf(f0.x, f0.x, fmaf(f2.x, f2.x, ks0));
            ks1 = fmaf(f0.y, f0.y, fmaf(f2.y, f2.y, ks1));
            ks2 = fmaf(f1.x, f1.x, fmaf(f3.x, f3.x, ks2));
            ks3 = fmaf(f1.y, f1.y, fmaf(f3.y, f3.y, ks3));
        }
        const __half2 kr_h2 = __float2half2_rn(rsqrtf(fmaxf((ks0 + ks1) + (ks2 + ks3), COSINE_NORM_FLOOR)));
        unsigned short* sk16 = reinterpret_cast<unsigned short*>(smem);
        const int kbase = (t >> 3) * 256 + ((t >> 2) & 1) * 64 + (t & 3);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            const unsigned pair = round4_pair(h2_bits(__hmul2(u32_h2(ku[j]), kr_h2)));
            const int d = 2 * j;
            sk16[kbase + (d >> 4) * 128 + (d & 3) * 16 + ((d >> 2) & 3) * 4] = (unsigned short)(pair & 0xFFFFu);
            sk16[kbase + ((d + 1) >> 4) * 128 + ((d + 1) & 3) * 16 + (((d + 1) >> 2) & 3) * 4] = (unsigned short)(pair >> 16);
        }
    }

    // 2. Load & normalize Q -> q0, q1
    FragA q0, q1;
    {
        const uint4* pq = reinterpret_cast<const uint4*>(src + h * 32);
        uint4 q4[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) q4[i] = valid ? pq[i] : zero4;
        const unsigned* qu = reinterpret_cast<const unsigned*>(q4);
        float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 f0 = __half22float2(u32_h2(qu[i * 4 + 0]));
            float2 f1 = __half22float2(u32_h2(qu[i * 4 + 1]));
            float2 f2 = __half22float2(u32_h2(qu[i * 4 + 2]));
            float2 f3 = __half22float2(u32_h2(qu[i * 4 + 3]));
            qs0 = fmaf(f0.x, f0.x, fmaf(f2.x, f2.x, qs0));
            qs1 = fmaf(f0.y, f0.y, fmaf(f2.y, f2.y, qs1));
            qs2 = fmaf(f1.x, f1.x, fmaf(f3.x, f3.x, qs2));
            qs3 = fmaf(f1.y, f1.y, fmaf(f3.y, f3.y, qs3));
        }
        const __half2 qr_h2 = __float2half2_rn(rsqrtf(fmaxf((qs0 + qs1) + (qs2 + qs3), COSINE_NORM_FLOOR)) * q_scale[h]);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            U32(q0)[j] = round4_pair(h2_bits(__hmul2(u32_h2(qu[j]), qr_h2)));
            U32(q1)[j] = round4_pair(h2_bits(__hmul2(u32_h2(qu[8 + j]), qr_h2)));
        }
    }
    __syncthreads();

    // 3. Scores (4-way interleaved acc[4]) + in-place FP16x2 bit-affine soft-max in p[4]
    FragA p[4];
    {
        __half2 tot0 = __float2half2_rn(0.0f), tot1 = tot0, tot2 = tot0, tot3 = tot0;
        const half* brow = bias + ((size_t)h * 64 + t) * 64;
        #pragma unroll
        for (int g = 0; g < 2; g++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                *reinterpret_cast<uint4*>(acc[j].x) = *reinterpret_cast<const uint4*>(brow + (g * 4 + j) * 8);
                load_b(b, smem, (g * 4 + j) * 2, role); mma(acc[j], q0, b);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) { load_b(b, smem, (g * 4 + j) * 2 + 1, role); mma(acc[j], q1, b); }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int pi = g * 2 + (j >> 1);
                const int off = (j & 1) * 4;
                const unsigned w0 = softmax_weight_pair(U32(acc[j])[0]);
                const unsigned w1 = softmax_weight_pair(U32(acc[j])[1]);
                const unsigned w2 = softmax_weight_pair(U32(acc[j])[2]);
                const unsigned w3 = softmax_weight_pair(U32(acc[j])[3]);
                U32(p[pi])[off + 0] = w0; tot0 = __hadd2(tot0, u32_h2(w0));
                U32(p[pi])[off + 1] = w1; tot1 = __hadd2(tot1, u32_h2(w1));
                U32(p[pi])[off + 2] = w2; tot2 = __hadd2(tot2, u32_h2(w2));
                U32(p[pi])[off + 3] = w3; tot3 = __hadd2(tot3, u32_h2(w3));
            }
        }
        const __half2 tsum = __hadd2(__hadd2(tot0, tot1), __hadd2(tot2, tot3));
        const float2 tf = __half22float2(tsum);
        const float total = h2f(f2h(tf.x + tf.y));
        const __half2 recip_h2 = __float2half2_rn(1.0f / total);
        #pragma unroll
        for (int pi = 0; pi < 4; pi++) {
            #pragma unroll
            for (int m = 0; m < 8; m++) {
                U32(p[pi])[m] = e4m3_pos_pair(h2_bits(__hmul2(u32_h2(U32(p[pi])[m]), recip_h2)));
            }
        }
    }
    __syncthreads();

    // 4. Load V -> reuse smem (sv), then 4-way interleaved P @ V
    {
        const uint4* pv = reinterpret_cast<const uint4*>(src + 2 * CH + h * 32);
        uint4 v4[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) v4[i] = valid ? pv[i] : zero4;
        const unsigned* vu = reinterpret_cast<const unsigned*>(v4);
        unsigned long long* sv64 = reinterpret_cast<unsigned long long*>(smem);
        const int vbase = (t >> 4) * 128 + (t & 3) * 16 + ((t >> 2) & 3) * 4;
        #pragma unroll
        for (int a = 0; a < 8; a++) {
            const unsigned r0 = round4_pair(vu[2 * a]), r1 = round4_pair(vu[2 * a + 1]);
            sv64[(vbase + (a >> 1) * 512 + (a & 1) * 64) >> 2] = (unsigned long long)r0 | ((unsigned long long)r1 << 32);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int nc = 0; nc < 4; nc++) zero(acc[nc]);
    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { load_b(b, smem, nc * 4 + kc, role); mma(acc[nc], p[kc], b); }
    }
    if (valid) {
        uint4* dst = reinterpret_cast<uint4*>(att + pix * CH + h * 32);
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) {
            dst[nc] = make_uint4(round4_pair(U32(acc[nc])[0]), round4_pair(U32(acc[nc])[1]),
                                 round4_pair(U32(acc[nc])[2]), round4_pair(U32(acc[nc])[3]));
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Global attention (1024 channels, 32 heads of 32 dims, N tokens).
// Packed key/value buffers, per head:
//   KT: B[dim][key], fragment (nc = key >> 3, kc = dim >> 4) at nc * 2 + kc           -> 2 * NK8 fragments
//   V : B[key][dim], fragment (nc = dim >> 3, kc = key >> 4) at nc * NK16 + kc        -> 4 * NK16 fragments
// with NK16 = ceil(N / 16), NK8 = 2 * NK16; the padding keys stay zero and are masked out.
#define GHEADS 32
#define GC 1024
#define LOGIT_LO_U32 0x3CAA3CAAu   // 1.30078125 - 3 * 0.044921875
#define LOGIT_HI_U32 0x3DBE3DBEu   // 1.30078125 + 3 * 0.044921875
#define AFFINE_ZERO  0x3D34        // half bits of 1.30078125

// Warp-contiguous token mapping: grid = (ceil(N/32), GHEADS/4), block = (128).
// Adjacent lanes handle adjacent tokens of the same head -> coalesced KT & V writes.
extern "C" __global__ void gkv_prep(const half* __restrict__ qkv, half* __restrict__ KT, half* __restrict__ V, int N, int NK16)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tok = (int)blockIdx.x * 32 + lane;
    const int h = (int)blockIdx.y * 4 + warp;
    if (tok >= N) return;

    const half* src = qkv + (size_t)tok * (3 * GC);
    const uint4* pk = reinterpret_cast<const uint4*>(src + GC + h * 32);
    const uint4* pv = reinterpret_cast<const uint4*>(src + 2 * GC + h * 32);
    uint4 k4[4], v4[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) { k4[i] = pk[i]; v4[i] = pv[i]; }
    const unsigned* ku = reinterpret_cast<const unsigned*>(k4);
    const unsigned* vu = reinterpret_cast<const unsigned*>(v4);

    float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float2 f0 = __half22float2(u32_h2(ku[i * 4 + 0]));
        float2 f1 = __half22float2(u32_h2(ku[i * 4 + 1]));
        float2 f2 = __half22float2(u32_h2(ku[i * 4 + 2]));
        float2 f3 = __half22float2(u32_h2(ku[i * 4 + 3]));
        ks0 = fmaf(f0.x, f0.x, fmaf(f2.x, f2.x, ks0));
        ks1 = fmaf(f0.y, f0.y, fmaf(f2.y, f2.y, ks1));
        ks2 = fmaf(f1.x, f1.x, fmaf(f3.x, f3.x, ks2));
        ks3 = fmaf(f1.y, f1.y, fmaf(f3.y, f3.y, ks3));
    }
    const __half2 kr_h2 = __float2half2_rn(rsqrtf(fmaxf((ks0 + ks1) + (ks2 + ks3), COSINE_NORM_FLOOR)));

    const size_t head_off = (size_t)h * (4 * NK16) * FRAG_HALVES;
    unsigned short* k16 = reinterpret_cast<unsigned short*>(KT + head_off);
    const int kbase = (tok >> 3) * 256 + ((tok >> 2) & 1) * 64 + (tok & 3);
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        const unsigned pair = round4_pair(h2_bits(__hmul2(u32_h2(ku[j]), kr_h2)));
        const int d = 2 * j;
        k16[kbase + (d >> 4) * 128 + (d & 3) * 16 + ((d >> 2) & 3) * 4] = (unsigned short)(pair & 0xFFFFu);
        k16[kbase + ((d + 1) >> 4) * 128 + ((d + 1) & 3) * 16 + (((d + 1) >> 2) & 3) * 4] = (unsigned short)(pair >> 16);
    }
    unsigned long long* v64 = reinterpret_cast<unsigned long long*>(V + head_off);
    const int vbase = (tok >> 4) * 128 + (tok & 3) * 16 + ((tok >> 2) & 3) * 4;
    #pragma unroll
    for (int a = 0; a < 8; a++) {
        const unsigned r0 = round4_pair(vu[2 * a]), r1 = round4_pair(vu[2 * a + 1]);
        v64[(vbase + (a >> 1) * (NK16 * 128) + (a & 1) * 64) >> 2] = (unsigned long long)r0 | ((unsigned long long)r1 << 32);
    }
}

__device__ __forceinline__ unsigned keep_pair_mask(int base_k, int N)
{
    return (base_k < N ? 0x0000FFFFu : 0u) | (base_k + 1 < N ? 0xFFFF0000u : 0u);
}

// One warp = 32 query tokens of one head (launched with 128 threads = 4 warps/block).
// q_scale[h] = attn_scale * sqrt(32) * SOFTMAX_SCALE.
extern "C" __global__ void gattn(const half* __restrict__ qkv, const half* __restrict__ KT, const half* __restrict__ V,
                                 half* __restrict__ att, const float* __restrict__ q_scale, int N, int NK16)
{
    const int lane = threadIdx.x & 31;
    const int role = (lane & 3) + 4 * (lane >> 4);
    const int task = (int)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int h = task % GHEADS;
    const int group = task / GHEADS;
    if (group * 32 >= N) return;
    int tok = group * 32 + lane;
    const bool ok = tok < N;
    if (!ok) tok = 0;
    const half* kt = KT + (size_t)h * (4 * NK16) * FRAG_HALVES;
    const half* vp = V + (size_t)h * (4 * NK16) * FRAG_HALVES;
    FragB b;

    FragA q0, q1;
    {
        const uint4* pq = reinterpret_cast<const uint4*>(qkv + (size_t)tok * (3 * GC) + h * 32);
        uint4 q4[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) q4[i] = ok ? pq[i] : make_uint4(0, 0, 0, 0);
        const unsigned* qu = reinterpret_cast<const unsigned*>(q4);
        float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 f0 = __half22float2(u32_h2(qu[i * 4 + 0]));
            float2 f1 = __half22float2(u32_h2(qu[i * 4 + 1]));
            float2 f2 = __half22float2(u32_h2(qu[i * 4 + 2]));
            float2 f3 = __half22float2(u32_h2(qu[i * 4 + 3]));
            qs0 = fmaf(f0.x, f0.x, fmaf(f2.x, f2.x, qs0));
            qs1 = fmaf(f0.y, f0.y, fmaf(f2.y, f2.y, qs1));
            qs2 = fmaf(f1.x, f1.x, fmaf(f3.x, f3.x, qs2));
            qs3 = fmaf(f1.y, f1.y, fmaf(f3.y, f3.y, qs3));
        }
        const __half2 qr_h2 = __float2half2_rn(rsqrtf(fmaxf((qs0 + qs1) + (qs2 + qs3), COSINE_NORM_FLOOR)) * q_scale[h]);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            U32(q0)[j] = round4_pair(h2_bits(__hmul2(u32_h2(qu[j]), qr_h2)));
            U32(q1)[j] = round4_pair(h2_bits(__hmul2(u32_h2(qu[8 + j]), qr_h2)));
        }
    }

    const unsigned init = (unsigned)AFFINE_ZERO | ((unsigned)AFFINE_ZERO << 16);
    const int n_nc = 2 * NK16;

    // Pass 1: soft-max denominator (4-way interleaved accumulators for HMMA throughput)
    float tot0 = 0.0f, tot1 = 0.0f;
    for (int nc0 = 0; nc0 < n_nc; nc0 += 4) {
        const int rem = min(4, n_nc - nc0);
        FragC acc[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int m = 0; m < 4; m++) U32(acc[j])[m] = init;
        }
        if (rem == 4) {
            #pragma unroll
            for (int j = 0; j < 4; j++) { load_b(b, kt, (nc0 + j) * 2, role);     mma(acc[j], q0, b); }
            #pragma unroll
            for (int j = 0; j < 4; j++) { load_b(b, kt, (nc0 + j) * 2 + 1, role); mma(acc[j], q1, b); }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int bk = (nc0 + j) * 8;
                const bool full = (bk + 7 < N);
                const float2 f0 = __half22float2(u32_h2(global_weight_pair(U32(acc[j])[0], LOGIT_LO_U32, LOGIT_HI_U32, full ? 0xFFFFFFFFu : keep_pair_mask(bk + 0, N))));
                const float2 f1 = __half22float2(u32_h2(global_weight_pair(U32(acc[j])[1], LOGIT_LO_U32, LOGIT_HI_U32, full ? 0xFFFFFFFFu : keep_pair_mask(bk + 2, N))));
                const float2 f2 = __half22float2(u32_h2(global_weight_pair(U32(acc[j])[2], LOGIT_LO_U32, LOGIT_HI_U32, full ? 0xFFFFFFFFu : keep_pair_mask(bk + 4, N))));
                const float2 f3 = __half22float2(u32_h2(global_weight_pair(U32(acc[j])[3], LOGIT_LO_U32, LOGIT_HI_U32, full ? 0xFFFFFFFFu : keep_pair_mask(bk + 6, N))));
                tot0 += (f0.x + f1.x) + (f2.x + f3.x);
                tot1 += (f0.y + f1.y) + (f2.y + f3.y);
            }
        } else {
            for (int j = 0; j < rem; j++) {
                load_b(b, kt, (nc0 + j) * 2, role);     mma(acc[j], q0, b);
                load_b(b, kt, (nc0 + j) * 2 + 1, role); mma(acc[j], q1, b);
                const int bk = (nc0 + j) * 8;
                __half2 s = __float2half2_rn(0.0f);
                #pragma unroll
                for (int m = 0; m < 4; m++)
                    s = __hadd2(s, u32_h2(global_weight_pair(U32(acc[j])[m], LOGIT_LO_U32, LOGIT_HI_U32, keep_pair_mask(bk + 2 * m, N))));
                const float2 f = __half22float2(s);
                tot0 += f.x; tot1 += f.y;
            }
        }
    }
    const float total = h2f(f2h(tot0 + tot1));
    const __half2 recip_h2 = __float2half2_rn(1.0f / total);

    // Pass 2: probabilities (E4M3) times values (2-way interleaved Q@K^T + 4-way P@V)
    FragC out[4];
    #pragma unroll
    for (int n = 0; n < 4; n++) zero(out[n]);
    for (int kc = 0; kc < NK16; kc++) {
        FragC sc[2];
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            #pragma unroll
            for (int m = 0; m < 4; m++) U32(sc[s])[m] = init;
        }
        const int nc_a = kc * 2, nc_b = kc * 2 + 1;
        load_b(b, kt, nc_a * 2, role);     mma(sc[0], q0, b);
        load_b(b, kt, nc_b * 2, role);     mma(sc[1], q0, b);
        load_b(b, kt, nc_a * 2 + 1, role); mma(sc[0], q1, b);
        load_b(b, kt, nc_b * 2 + 1, role); mma(sc[1], q1, b);

        FragA p;
        const bool full = (nc_b * 8 + 7 < N);
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            const int bk = (nc_a + s) * 8;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                const unsigned mask = full ? 0xFFFFFFFFu : keep_pair_mask(bk + 2 * m, N);
                const unsigned w = global_weight_pair(U32(sc[s])[m], LOGIT_LO_U32, LOGIT_HI_U32, mask);
                U32(p)[s * 4 + m] = e4m3_pos_pair(h2_bits(__hmul2(u32_h2(w), recip_h2)));
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; n++) { load_b(b, vp, n * NK16 + kc, role); mma(out[n], p, b); }
    }
    if (ok) {
        uint4* dst = reinterpret_cast<uint4*>(att + (size_t)tok * GC + h * 32);
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            dst[n] = make_uint4(round4_pair(U32(out[n])[0]), round4_pair(U32(out[n])[1]),
                                round4_pair(U32(out[n])[2]), round4_pair(U32(out[n])[3]));
        }
    }
}
