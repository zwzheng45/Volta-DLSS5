// Token-local feed-forward cores of the wider stages (one token per lane, 32 tokens per warp).
//
// Optimized for Volta (sm_70):
//   - branch_expand: 2/4 warps per block cooperatively stage the 32 tokens of x into bank-conflict-free
//     shared memory (padded by +8 halves/row), cutting global x reads 2x-4x, and stream 32 hidden channels
//     at a time directly into out[4] using FP16x2 gate_act_pair (~56 regs, zero spills).
//   - split_group: 4 warps per block sharing group weights in L1, streaming 32 hidden channels at a time
//     directly into out[8] using FP16x2 gate_act_pair (eliminating 244 B local memory spills).
#include "common.cuh"

#ifndef GROUPS
#define GROUPS 2          // channels / 32 of the branched feed-forward (2, 4, 8)
#endif
#define XFRAGS (2 * GROUPS)
#define XC (32 * GROUPS)
#define SX_STRIDE (XC + 8)   // +16 bytes/row -> conflict-free LDS.128 across 32 lanes
#define BWARPS (GROUPS == 2 ? 2 : 4)

__device__ __forceinline__ void load_a(FragA& a, const half* src, bool ok)
{
    const uint4* p = reinterpret_cast<const uint4*>(src);
    uint4 v0 = p[0], v1 = p[1];
    if (!ok) { v0 = make_uint4(0, 0, 0, 0); v1 = v0; }
    uint4* d = reinterpret_cast<uint4*>(a.x);
    d[0] = v0; d[1] = v1;
}

__device__ __forceinline__ uint4 published(const FragC& c)
{
    const unsigned* u = reinterpret_cast<const unsigned*>(c.x);
    return make_uint4(round4_pair(u[0]), round4_pair(u[1]), round4_pair(u[2]), round4_pair(u[3]));
}

// Branched feed-forward core (C = 32 * GROUPS):
//   t[o] = publish( sum_b publish(gate(x @ E[o][b])) @ P[o][b] )
// Block = BWARPS warps covering the same 32 tokens for BWARPS consecutive output heads o.
//   grid = (ceil(T / 32), GROUPS / BWARPS), block = (32 * BWARPS)
extern "C" __global__ void branch_expand(const half* __restrict__ x, half* __restrict__ t,
                                         const half* __restrict__ w_exp, const half* __restrict__ w_bp, int T)
{
    __shared__ __align__(16) half sx[32 * SX_STRIDE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int role = (lane & 3) + 4 * (lane >> 4);
    const int base_tok = (int)blockIdx.x * 32;
    if (base_tok >= T) return;

    // Cooperatively load 32 tokens x XC halves into bank-conflict-free shared memory (16 bytes per thread step).
    const int vecs_per_row = XC >> 3;  // uint4 chunks per token (8, 16, 32)
    const int total_vecs = 32 * vecs_per_row;
    const int nthreads = 32 * BWARPS;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int idx = tid; idx < total_vecs; idx += nthreads) {
        const int r = idx / vecs_per_row;
        const int c8 = idx % vecs_per_row;
        const int gtok = base_tok + r;
        const uint4 val = (gtok < T) ? *reinterpret_cast<const uint4*>(x + (size_t)gtok * XC + c8 * 8) : zero4;
        *reinterpret_cast<uint4*>(sx + r * SX_STRIDE + c8 * 8) = val;
    }
    __syncthreads();

    const int o = (int)blockIdx.y * BWARPS + warp;
    const int tok = base_tok + lane;
    const bool ok = tok < T;
    const half* sx_row = sx + lane * SX_STRIDE;
    const half* we = w_exp + (size_t)o * (16 * XFRAGS) * FRAG_HALVES;
    const half* wp = w_bp + (size_t)o * 32 * FRAG_HALVES;

    FragB b;
    FragC out[4];
    #pragma unroll
    for (int nc = 0; nc < 4; nc++) zero(out[nc]);

    #pragma unroll 1
    for (int br = 0; br < 4; br++) {
        FragC acc[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) zero(acc[j]);
        #pragma unroll 2
        for (int kc = 0; kc < XFRAGS; kc++) {
            FragA xa;
            const uint4* sp = reinterpret_cast<const uint4*>(sx_row + kc * 16);
            uint4* da = reinterpret_cast<uint4*>(xa.x);
            da[0] = sp[0]; da[1] = sp[1];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                load_b(b, we, (br * 4 + j) * XFRAGS + kc, role);
                mma(acc[j], xa, b);
            }
        }
        FragA h0, h1;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            U32(h0)[m]     = round4_pair(gate_act_pair(U32(acc[0])[m]));
            U32(h0)[4 + m] = round4_pair(gate_act_pair(U32(acc[1])[m]));
            U32(h1)[m]     = round4_pair(gate_act_pair(U32(acc[2])[m]));
            U32(h1)[4 + m] = round4_pair(gate_act_pair(U32(acc[3])[m]));
        }
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { load_b(b, wp, nc * 8 + br * 2, role);     mma(out[nc], h0, b); }
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { load_b(b, wp, nc * 8 + br * 2 + 1, role); mma(out[nc], h1, b); }
    }
    if (ok) {
        uint4* dst = reinterpret_cast<uint4*>(t + (size_t)tok * XC + o * 32);
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) dst[nc] = published(out[nc]);
    }
}

// Split-family grouped MLP (512 channels, 8 groups of 64), 4 warps/block sharing group weights in L1:
//   u[g] = publish( gate(h[g] @ E[g]) @ P[g] ),  E[g]: [64][256], P[g]: [256][64]
//   grid = (ceil(T / 128), 8), block = (128)
extern "C" __global__ void split_group(const half* __restrict__ h, half* __restrict__ u,
                                       const half* __restrict__ w_e, const half* __restrict__ w_p, int T)
{
    const int lane = threadIdx.x & 31;
    const int role = (lane & 3) + 4 * (lane >> 4);
    const int group = (int)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int g = (int)blockIdx.y;
    if (group * 32 >= T) return;
    int tok = group * 32 + lane;
    const bool ok = tok < T;
    if (!ok) tok = 0;
    const half* we = w_e + (size_t)g * 128 * FRAG_HALVES;
    const half* wp = w_p + (size_t)g * 128 * FRAG_HALVES;
    FragB b;

    FragA hg[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) load_a(hg[k], h + (size_t)tok * 512 + g * 64 + k * 16, ok);

    FragC out[8];
    #pragma unroll
    for (int nc = 0; nc < 8; nc++) zero(out[nc]);

    // Stream 32 hidden channels at a time (8 chunks of 32 = 256 hidden units) -> zero spills!
    #pragma unroll
    for (int chunk = 0; chunk < 8; chunk++) {
        FragC acc[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) zero(acc[j]);
        #pragma unroll
        for (int kc = 0; kc < 4; kc++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) { load_b(b, we, (chunk * 4 + j) * 4 + kc, role); mma(acc[j], hg[kc], b); }
        }
        FragA h0, h1;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            U32(h0)[m]     = gate_act_pair(U32(acc[0])[m]);
            U32(h0)[4 + m] = gate_act_pair(U32(acc[1])[m]);
            U32(h1)[m]     = gate_act_pair(U32(acc[2])[m]);
            U32(h1)[4 + m] = gate_act_pair(U32(acc[3])[m]);
        }
        #pragma unroll
        for (int nc = 0; nc < 8; nc++) { load_b(b, wp, nc * 16 + chunk * 2, role);     mma(out[nc], h0, b); }
        #pragma unroll
        for (int nc = 0; nc < 8; nc++) { load_b(b, wp, nc * 16 + chunk * 2 + 1, role); mma(out[nc], h1, b); }
    }
    if (ok) {
        uint4* dst = reinterpret_cast<uint4*>(u + (size_t)tok * 512 + g * 64);
        #pragma unroll
        for (int nc = 0; nc < 8; nc++) dst[nc] = published(out[nc]);
    }
}
