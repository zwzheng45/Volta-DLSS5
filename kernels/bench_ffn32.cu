// Micro-benchmark: fused C32 feed-forward (32 -> 128 -> 32, quadratic gate, cosine residual),
// one token per lane, 32 tokens per warp.  Variants selected by defines:
//   BENCH_ACT   0 none, 1 plain float gate, 2 reference half staging
//   VD_E4M3     0 off, 1 exact float trick
//   BENCH_RES   0 scalar residual, 1 residual folded into the tensor-core accumulate (w2x = [w2; diag(cos)])
//   BENCH_BPACK 0 row-major B via load_matrix_sync, 1 pre-swizzled B (two 16-byte loads per lane)
#include "common.cuh"

#ifndef BENCH_ACT
#define BENCH_ACT 2
#endif
#ifndef BENCH_RES
#define BENCH_RES 0
#endif
#ifndef BENCH_BPACK
#define BENCH_BPACK 0
#endif

__device__ __forceinline__ float act_fn(float v)
{
#if BENCH_ACT == 0
    return v;
#elif BENCH_ACT == 1
    float c = fminf(fmaxf(v, -4.0f), 4.0f);
    float lin = fabsf(c) * -0.055908203125f + 0.447265625f;
    return v * (c * lin + 0.89453125f);
#else
    return qgate_act(v);
#endif
}

// B fragment (16 k x 8 n).  Packed form: fragment f at wp + f*128 halves, lane role u = (lane&3) + 4*(lane>>4),
// 16 halves per role.
__device__ __forceinline__ void load_b(FragB& b, const half* w, int ldm, const half* wp, int frag, int role)
{
#if BENCH_BPACK
    const uint4* q = reinterpret_cast<const uint4*>(wp + (size_t)frag * 128 + role * 16);
    uint4 lo = q[0], hi = q[1];
    uint4* d = reinterpret_cast<uint4*>(b.x);
    d[0] = lo; d[1] = hi;
#else
    wmma::load_matrix_sync(b, w, ldm);
#endif
}

extern "C" __global__ void ffn32(const half* __restrict__ x, half* __restrict__ y,
                                 const half* __restrict__ w1,   // [32][128]
                                 const half* __restrict__ w2,   // [160][32]  (rows 128.. = diag(cos))
                                 const half* __restrict__ cosv, // [32]
                                 const half* __restrict__ w1p,  // packed fragments, order (n8 chunk, k16 chunk)
                                 const half* __restrict__ w2p,  // packed fragments, order (n8 chunk, k16 chunk)
                                 int ntokens)
{
    const int lane = threadIdx.x & 31;
    const int role = (lane & 3) + 4 * (lane >> 4);
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int stride = gridDim.x * warps_per_block;
    const int ngroups = ntokens >> 5;
    for (int group = blockIdx.x * warps_per_block + warp; group < ngroups; group += stride) {
        const half* xt = x + ((size_t)group * 32 + lane) * 32;
        FragA a0, a1;
        load16(a0, xt);
        load16(a1, xt + 16);

        FragA hid[8];
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            FragB b;
            FragC acc;
            wmma::fill_fragment(acc, __float2half(0.0f));
            load_b(b, w1 + n * 8, 128, w1p, n * 2, role);
            wmma::mma_sync(acc, a0, b, acc);
            load_b(b, w1 + 16 * 128 + n * 8, 128, w1p, n * 2 + 1, role);
            wmma::mma_sync(acc, a1, b, acc);
            #pragma unroll
            for (int i = 0; i < 8; i++)
#if BENCH_ACT == 0 && VD_E4M3 == 0
                hid[n >> 1].x[(n & 1) * 8 + i] = acc.x[i];
#else
                hid[n >> 1].x[(n & 1) * 8 + i] = f2h(e4m3_rt(act_fn(h2f(acc.x[i]))));
#endif
        }

        half out[32];
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            FragC acc;
            wmma::fill_fragment(acc, __float2half(0.0f));
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                FragB b;
                load_b(b, w2 + k * 16 * 32 + n * 8, 32, w2p, n * 10 + k, role);
                wmma::mma_sync(acc, hid[k], b, acc);
            }
#if BENCH_RES
            {
                FragB b;
                load_b(b, w2 + 128 * 32 + n * 8, 32, w2p, n * 10 + 8, role);
                wmma::mma_sync(acc, a0, b, acc);
                load_b(b, w2 + 144 * 32 + n * 8, 32, w2p, n * 10 + 9, role);
                wmma::mma_sync(acc, a1, b, acc);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) out[n * 8 + i] = acc.x[i];
#else
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int c = n * 8 + i;
                float skip = h2f(c < 16 ? a0.x[c] : a1.x[c - 16]);
                out[c] = f2h(h2f(acc.x[i]) + skip * h2f(cosv[c]));
            }
#endif
        }
        uint4* dst = reinterpret_cast<uint4*>(y + ((size_t)group * 32 + lane) * 32);
        const uint4* src = reinterpret_cast<const uint4*>(out);
        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    }
}
