// High-throughput CTA-tiled shared-memory WMMA GEMM for Volta (sm_70):
//   C[M][N] = epilogue( A[M][K] @ Bt[N][K]^T  (+ R[M][N] * Dvec[N]) )
//
// Uses wmma m16n16k16 (row_major A, col_major B = Bt row-major [N][K]) with single-buffered
// bank-conflict-free shared memory (SSTRIDE = BK + 8 halves) + register prefetching to overlap
// global LDG with HMMA Tensor Core execution while maintaining high SM occupancy.
//
// When KS == 1, the epilogue (residual + quadratic gate activation + 4-bit publish) is fused
// directly into gemm16 using per-warp 16x16 staging inside sA.
// When KS > 1, gemm16 writes [KS][M][N] partial sums and gemm16_reduce fuses the FP32 reduction
// and epilogue in a single memory-bound pass (~6 us).
#include "common.cuh"

#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 128
#endif
#ifndef BK
#define BK 32
#endif
#ifndef WM
#define WM 2
#endif
#ifndef WN
#define WN 4
#endif
#ifndef KS
#define KS 1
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

#define NWARPS (WM * WN)
#define NTHREADS (NWARPS * 32)
#define TM (BM / WM / 16)
#define TN (BN / WN / 16)
#define SSTRIDE (BK + 8)

__device__ __forceinline__ uint4 epilogue_vec(
    const unsigned* v, const half* rptr, const half* dptr)
{
    unsigned u[4];
#if GEMM_RES
    const uint4 rv = *reinterpret_cast<const uint4*>(rptr);
    const uint4 dv = *reinterpret_cast<const uint4*>(dptr);
    const unsigned* ru = reinterpret_cast<const unsigned*>(&rv);
    const unsigned* du = reinterpret_cast<const unsigned*>(&dv);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        u[j] = h2_bits(__hfma2(u32_h2(ru[j]), u32_h2(du[j]), u32_h2(v[j])));
    }
#else
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = v[j];
#endif
#if GEMM_ACT
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = gate_act_pair(u[j]);
#endif
#if GEMM_ROUND
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = round4_pair(u[j]);
#endif
    return make_uint4(u[0], u[1], u[2], u[3]);
}

extern "C" __global__ void gemm16(
    const half* __restrict__ A,
    const half* __restrict__ Bt,
    half* __restrict__ C,
    const half* __restrict__ R,
    const half* __restrict__ Dvec,
    int M, int K, int N, int tiles_n)
{
    __shared__ union {
        struct {
            __align__(16) half A[BM * SSTRIDE];
            __align__(16) half B[BN * SSTRIDE];
        } ab;
        __align__(16) half C[NWARPS * 16 * 24];  // stride 24 halves -> bank-conflict-free wmma store
    } smem;
    half* sA = smem.ab.A;
    half* sB = smem.ab.B;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WN;
    const int wn = warp % WN;

    const int tile = (int)blockIdx.x;
    const int ks = (int)blockIdx.y;
    const int tile_n = tile % tiles_n;
    const int tile_m = tile / tiles_n;
    const int row0 = tile_m * BM;
    const int col0 = tile_n * BN;
    if (row0 >= M) return;

    const int k_blocks = K / BK;
    const int kb_begin = (ks * k_blocks) / KS;
    const int kb_end = ((ks + 1) * k_blocks) / KS;
    const int k_begin = kb_begin * BK;
    const int k_end = kb_end * BK;

    wmma::fragment<wmma::accumulator, 16, 16, 16, half> acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            wmma::fill_fragment(acc[i][j], __float2half(0.0f));

    constexpr int VECS_PER_ROW = BK / 8;
    constexpr int A_VECS = BM * VECS_PER_ROW;
    constexpr int B_VECS = BN * VECS_PER_ROW;
    constexpr int A_ITERS = (A_VECS + NTHREADS - 1) / NTHREADS;
    constexpr int B_ITERS = (B_VECS + NTHREADS - 1) / NTHREADS;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    uint4 regA[A_ITERS];
    uint4 regB[B_ITERS];

    auto prefetch = [&](int k0) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; it++) {
            const int idx = tid + it * NTHREADS;
            if (idx < A_VECS) {
                const int r = idx / VECS_PER_ROW;
                const int c8 = idx % VECS_PER_ROW;
                const int gr = row0 + r;
                regA[it] = (gr < M) ? *reinterpret_cast<const uint4*>(A + (size_t)gr * K + k0 + c8 * 8) : zero4;
            }
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; it++) {
            const int idx = tid + it * NTHREADS;
            if (idx < B_VECS) {
                const int r = idx / VECS_PER_ROW;
                const int c8 = idx % VECS_PER_ROW;
                const int gc = col0 + r;
                regB[it] = (gc < N) ? *reinterpret_cast<const uint4*>(Bt + (size_t)gc * K + k0 + c8 * 8) : zero4;
            }
        }
    };

    auto commit = [&]() {
        #pragma unroll
        for (int it = 0; it < A_ITERS; it++) {
            const int idx = tid + it * NTHREADS;
            if (idx < A_VECS) {
                const int r = idx / VECS_PER_ROW;
                const int c8 = idx % VECS_PER_ROW;
                *reinterpret_cast<uint4*>(sA + r * SSTRIDE + c8 * 8) = regA[it];
            }
        }
        #pragma unroll
        for (int it = 0; it < B_ITERS; it++) {
            const int idx = tid + it * NTHREADS;
            if (idx < B_VECS) {
                const int r = idx / VECS_PER_ROW;
                const int c8 = idx % VECS_PER_ROW;
                *reinterpret_cast<uint4*>(sB + r * SSTRIDE + c8 * 8) = regB[it];
            }
        }
    };

    prefetch(k_begin);
    commit();
    __syncthreads();

    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        if (k0 + BK < k_end) prefetch(k0 + BK);

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[TM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[TN];
            #pragma unroll
            for (int i = 0; i < TM; i++)
                wmma::load_matrix_sync(fa[i], sA + (wm * TM * 16 + i * 16) * SSTRIDE + kk, SSTRIDE);
            #pragma unroll
            for (int j = 0; j < TN; j++)
                wmma::load_matrix_sync(fb[j], sB + (wn * TN * 16 + j * 16) * SSTRIDE + kk, SSTRIDE);
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }

        if (k0 + BK < k_end) {
            __syncthreads();
            commit();
            __syncthreads();
        }
    }

#if KS > 1
    // Partial slice write (epilogue is fused into gemm16_reduce).
    half* Cslice = C + (size_t)ks * M * N;
    __syncthreads();
    if (row0 + BM <= M) {
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < TN; j++)
                wmma::store_matrix_sync(Cslice + (size_t)(row0 + wm * TM * 16 + i * 16) * N + col0 + wn * TN * 16 + j * 16,
                                        acc[i][j], N, wmma::mem_row_major);
    } else {
        half* myC = smem.C + warp * (16 * 24);
        const int rr = lane >> 1;
        const int cc = (lane & 1) * 8;
        #pragma unroll
        for (int i = 0; i < TM; i++) {
            const int rbase = row0 + wm * TM * 16 + i * 16;
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                wmma::store_matrix_sync(myC, acc[i][j], 24, wmma::mem_row_major);
                __syncwarp();
                if (rbase + rr < M) {
                    const int cbase = col0 + wn * TN * 16 + j * 16;
                    *reinterpret_cast<uint4*>(Cslice + (size_t)(rbase + rr) * N + cbase + cc) =
                        *reinterpret_cast<const uint4*>(myC + rr * 24 + cc);
                }
            }
        }
    }
#elif (GEMM_RES == 0 && GEMM_ACT == 0 && GEMM_ROUND == 0)
    // Pure GEMM fast path: direct store when tile fits inside M.
    if (row0 + BM <= M) {
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < TN; j++)
                wmma::store_matrix_sync(C + (size_t)(row0 + wm * TM * 16 + i * 16) * N + col0 + wn * TN * 16 + j * 16,
                                        acc[i][j], N, wmma::mem_row_major);
    } else {
        __syncthreads();
        half* myC = smem.C + warp * (16 * 24);
        const int rr = lane >> 1;
        const int cc = (lane & 1) * 8;
        #pragma unroll
        for (int i = 0; i < TM; i++) {
            const int rbase = row0 + wm * TM * 16 + i * 16;
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                wmma::store_matrix_sync(myC, acc[i][j], 24, wmma::mem_row_major);
                __syncwarp();
                if (rbase + rr < M) {
                    const int cbase = col0 + wn * TN * 16 + j * 16;
                    *reinterpret_cast<uint4*>(C + (size_t)(rbase + rr) * N + cbase + cc) =
                        *reinterpret_cast<const uint4*>(myC + rr * 24 + cc);
                }
            }
        }
    }
#else
    // Fused epilogue through per-warp bank-conflict-free 16x24 staging in smem.C.
    __syncthreads();
    half* myC = smem.C + warp * (16 * 24);
    const int rr = lane >> 1;
    const int cc = (lane & 1) * 8;
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        const int rbase = row0 + wm * TM * 16 + i * 16;
        const int gr = rbase + rr;
        const bool ok_row = gr < M;
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            wmma::store_matrix_sync(myC, acc[i][j], 24, wmma::mem_row_major);
            __syncwarp();
            if (ok_row) {
                const int gc = col0 + wn * TN * 16 + j * 16 + cc;
                const uint4 raw = *reinterpret_cast<const uint4*>(myC + rr * 24 + cc);
                *reinterpret_cast<uint4*>(C + (size_t)gr * N + gc) =
                    epilogue_vec(reinterpret_cast<const unsigned*>(&raw),
                                 R + (size_t)gr * N + gc,
                                 Dvec + gc);
            }
        }
    }
#endif
}

#if KS > 1
// Reduces [KS][M][N] partial sums in FP32 and applies fused epilogue (1 thread = 8 halves = 1 uint4).
extern "C" __global__ void gemm16_reduce(
    const half* __restrict__ P,
    half* __restrict__ C,
    const half* __restrict__ R,
    const half* __restrict__ Dvec,
    int M, int N)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total_vecs = ((long long)M * N) >> 3;
    if (id >= total_vecs) return;
    const long long stride_vecs = total_vecs;
    const uint4* src = reinterpret_cast<const uint4*>(P) + id;

    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < KS; k++) {
        const uint4 v = src[(size_t)k * stride_vecs];
        const half* h = reinterpret_cast<const half*>(&v);
        #pragma unroll
        for (int i = 0; i < 8; i++) s[i] += h2f(h[i]);
    }
    const int col = (int)((id * 8) % N);
#if GEMM_RES
    const uint4 rv = reinterpret_cast<const uint4*>(R)[id];
    const uint4 dv = *reinterpret_cast<const uint4*>(Dvec + col);
    const half* rh = reinterpret_cast<const half*>(&rv);
    const half* dh = reinterpret_cast<const half*>(&dv);
    #pragma unroll
    for (int i = 0; i < 8; i++) s[i] = fmaf(h2f(rh[i]), h2f(dh[i]), s[i]);
#endif
    half out_h[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) out_h[i] = f2h(s[i]);
    unsigned u[4];
    const unsigned* oh = reinterpret_cast<const unsigned*>(out_h);
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = oh[j];
#if GEMM_ACT
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = gate_act_pair(u[j]);
#endif
#if GEMM_ROUND
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = round4_pair(u[j]);
#endif
    reinterpret_cast<uint4*>(C)[id] = make_uint4(u[0], u[1], u[2], u[3]);
}
#endif
