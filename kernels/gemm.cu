// Generic register-tiled dense layer on a token array:
//   C[M][N] = epilogue( A[M][K] @ B[K][N]  (+ R[M][N] * diag) )
// One warp owns a tile of MA*32 tokens x NB*8 output columns and keeps the MA*NB half
// accumulators in registers while it walks K in steps of 16.
//
// With KSPLIT > 1 a block is KSPLIT warps working on the same tile, each on its own slice of K
// (more warps for small token counts, and shorter half-precision partial sums).  The partial sums
// meet in shared memory, are added in single precision and the warps share the epilogue.
//
// Compile-time parameters:
//   MA, NB        tile shape (accumulator fragments = MA * NB)
//   KSPLIT        warps per tile (1, 2, 4, 8; must divide MA * NB)
//   GEMM_RES      1: add R * diag (per-channel scale as sparse B fragments)
//   GEMM_ACT      1: quadratic gate activation on the result
//   GEMM_ROUND    1: publish (round to 4 significant bits)
#include "common.cuh"

#ifndef MA
#define MA 4
#endif
#ifndef NB
#define NB 4
#endif
#ifndef KSPLIT
#define KSPLIT 1
#endif
#ifndef GEMM_RES
#define GEMM_RES 0
#endif
#ifndef GEMM_ACT
#define GEMM_ACT 0
#endif
#ifndef GEMM_ROUND
#define GEMM_ROUND 0
#endif
#define ACCS (MA * NB)

__device__ __forceinline__ uint4 finish(const unsigned* v)
{
    unsigned u[4];
#if GEMM_ACT
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = gate_act_pair(v[j]);
#else
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = v[j];
#endif
#if GEMM_ROUND
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = round4_pair(u[j]);
#endif
    return make_uint4(u[0], u[1], u[2], u[3]);
}

extern "C" __global__ void gemm(
    const half* __restrict__ A, const half* __restrict__ Bp, half* __restrict__ C,
    const half* __restrict__ R, const half* __restrict__ Dp,
    int M, int K, int N, int tiles_n)
{
    const int lane = threadIdx.x & 31;
    const int role = (lane & 3) + 4 * (lane >> 4);
#if KSPLIT > 1
    extern __shared__ __align__(16) half smem[];
    const int slice = threadIdx.x >> 5;
    const int tile = (int)blockIdx.x;
#else
    const int slice = 0;
    const int tile = (int)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
#endif
    const int tile_n = tile % tiles_n;
    const int tile_m = tile / tiles_n;
    const int kchunks = K >> 4;
    const int kc_begin = (slice * kchunks) / KSPLIT;
    const int kc_end = ((slice + 1) * kchunks) / KSPLIT;
    const int nc0 = tile_n * NB;
    const int tok0 = tile_m * MA * 32 + lane;
    if (tile_m * MA * 32 >= M) return;   // uniform across the block

    int tok[MA];
    bool ok[MA];
    #pragma unroll
    for (int a = 0; a < MA; a++) {
        tok[a] = tok0 + a * 32;
        ok[a] = tok[a] < M;
        if (!ok[a]) tok[a] = 0;
    }

    FragC acc[MA][NB];
#if GEMM_RES
    if (slice == 0) {
        uint4 dvals[NB];
        #pragma unroll
        for (int n = 0; n < NB; n++)
            dvals[n] = *reinterpret_cast<const uint4*>(Dp + (size_t)(nc0 + n) * 8);
        #pragma unroll
        for (int a = 0; a < MA; a++) {
            const half* rptr = ok[a] ? (R + (size_t)tok[a] * N + (size_t)nc0 * 8) : nullptr;
            #pragma unroll
            for (int n = 0; n < NB; n++) {
                if (ok[a]) {
                    const uint4 rv = *reinterpret_cast<const uint4*>(rptr + n * 8);
                    const unsigned* ru = reinterpret_cast<const unsigned*>(&rv);
                    const unsigned* du = reinterpret_cast<const unsigned*>(&dvals[n]);
                    #pragma unroll
                    for (int m = 0; m < 4; m++) U32(acc[a][n])[m] = h2_bits(__hmul2(u32_h2(ru[m]), u32_h2(du[m])));
                } else {
                    zero(acc[a][n]);
                }
            }
        }
    } else {
        #pragma unroll
        for (int a = 0; a < MA; a++)
            #pragma unroll
            for (int n = 0; n < NB; n++) zero(acc[a][n]);
    }
#else
    #pragma unroll
    for (int a = 0; a < MA; a++) {
        #pragma unroll
        for (int n = 0; n < NB; n++) zero(acc[a][n]);
    }
#endif

    for (int kc = kc_begin; kc < kc_end; kc++) {
        FragA a_frag[MA];
        #pragma unroll
        for (int a = 0; a < MA; a++) {
            const uint4* p = reinterpret_cast<const uint4*>(A + (size_t)tok[a] * K + (size_t)kc * 16);
            uint4 v0 = p[0], v1 = p[1];
            if (!ok[a]) { v0 = make_uint4(0, 0, 0, 0); v1 = v0; }
            uint4* d = reinterpret_cast<uint4*>(a_frag[a].x);
            d[0] = v0; d[1] = v1;
        }
        #pragma unroll
        for (int n = 0; n < NB; n++) {
            FragB b;
            load_b(b, Bp, (nc0 + n) * kchunks + kc, role);
            #pragma unroll
            for (int a = 0; a < MA; a++) mma(acc[a][n], a_frag[a], b);
        }
    }

#if KSPLIT == 1
    #pragma unroll
    for (int a = 0; a < MA; a++) {
        if (!ok[a]) continue;
        half* dst = C + (size_t)tok[a] * N + (size_t)nc0 * 8;
        #pragma unroll
        for (int n = 0; n < NB; n++) *reinterpret_cast<uint4*>(dst + n * 8) = finish(U32(acc[a][n]));
    }
#else
    // partial sums: smem[slice][accumulator][lane] (16 bytes each)
    uint4* sp = reinterpret_cast<uint4*>(smem);
    #pragma unroll
    for (int a = 0; a < MA; a++) {
        #pragma unroll
        for (int n = 0; n < NB; n++)
            sp[(slice * ACCS + a * NB + n) * 32 + lane] = *reinterpret_cast<const uint4*>(acc[a][n].x);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ACCS / KSPLIT; j++) {
        const int idx = j * KSPLIT + slice;      // this warp's share of the accumulators
        const int a = idx / NB, n = idx % NB;
        const int t = tok0 + a * 32;
        float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < KSPLIT; k++) {
            const uint4 v = sp[(k * ACCS + idx) * 32 + lane];
            const half* h = reinterpret_cast<const half*>(&v);
            #pragma unroll
            for (int i = 0; i < 8; i++) s[i] += h2f(h[i]);
        }
        half r[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) r[i] = f2h(s[i]);
        if (t < M)
            *reinterpret_cast<uint4*>(C + (size_t)t * N + (size_t)(nc0 + n) * 8) = finish(reinterpret_cast<const unsigned*>(r));
    }
#endif
}
