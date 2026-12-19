// Fused C32 window block (the 32-channel stages of the DLSS-NR U-Net):
//   feed-forward 32 -> 128 -> 32 (quadratic gate) with cosine residual,
//   single-head 8x8 window cosine attention with the vendor bit-affine soft-max,
//   projection with cosine residual.
// One CUDA block = one 8x8 window = 64 threads; lane = token.  Keys and values are exchanged
// through shared memory in packed B-fragment order.
//
// Optimized for Volta (sm_70):
//   - Streaming FFN (32 hidden channels per chunk directly into y_acc[4], eliminating hid[8]).
//   - Sequential V -> K -> Q projection directly into smem/registers (eliminating qf/kf/vv arrays).
//   - In-place FP16x2 bit-affine soft-max + E4M3 quantization directly in p[4] (eliminating float w[64]).
//   - Native FP16x2 gate_act_pair / softmax_weight_pair / e4m3_pos_pair.
//
// Compile-time variants:
//   IN_MODE   0 plain      in0 = x[H][W][32]
//             1 adapter    in0 = features[H][W][16]            (block 0)
//             2 post       in0 = skip[H][W][32] (raw block-0 output, published on load),
//                          in1 = value[H/2][W/2][32]           (post block)
//   OUT_MODE  0 raw        out[H][W][32]
//             1 publish    out[H][W][32], rounded to 4 significant bits
//             2 head       out[H][W][4]  = z @ [out_gain; out_conv]
#include "common.cuh"

#ifndef IN_MODE
#define IN_MODE 0
#endif
#ifndef OUT_MODE
#define OUT_MODE 1
#endif

extern "C" __global__ void win32(
    const half* __restrict__ in0, const half* __restrict__ in1, half* __restrict__ out,
    const half* __restrict__ w_in,    // IN 1: adapter packed (4 frags); IN 2: diag merge_sin (4) then diag merge_cos (4)
    const half* __restrict__ w1,      // 32 frags  [32][128]
    const half* __restrict__ w2,      // 32 frags  [128][32]
    const half* __restrict__ d_ffn,   // 4 frags   diag(ffn_cos_skip)
    const half* __restrict__ w_qkv,   // 24 frags  [32][96]
    const half* __restrict__ bias,    // [64][64]  pre-biased affine
    const half* __restrict__ w_proj,  // 8 frags   [32][32]
    const half* __restrict__ d_attn,  // 4 frags   diag(attn_cos_skip)
    const half* __restrict__ w_out,   // OUT 2: 2 frags [32][8]
    float q_scale,                    // attn_scale * SOFTMAX_SCALE
    int H, int W, int oy0, int ox0)
{
    extern __shared__ __align__(16) half smem[];
    half* sk = smem;                    // k^T, B[dim][key]: 16 fragments
    half* sv = smem + 16 * FRAG_HALVES; // v,   B[key][dim]: 16 fragments

    const int t = threadIdx.x;          // token inside the window, row-major 8x8
    const int lane = t & 31;
    const int role = (lane & 3) + 4 * (lane >> 4);
    const int gy = (int)blockIdx.y * 8 + oy0 + (t >> 3);
    const int gx = (int)blockIdx.x * 8 + ox0 + (t & 7);
    const bool valid = gy >= 0 && gy < H && gx >= 0 && gx < W;
    const size_t pix = valid ? (size_t)gy * W + gx : 0;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    FragB b;
    FragC acc[4];
    FragA x0, x1;

    // ---- input ------------------------------------------------------------------------------
#if IN_MODE == 0
    {
        const uint4* p = reinterpret_cast<const uint4*>(in0 + pix * 32);
        uint4 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
        if (!valid) { v0 = zero4; v1 = zero4; v2 = zero4; v3 = zero4; }
        uint4* d0 = reinterpret_cast<uint4*>(x0.x); uint4* d1 = reinterpret_cast<uint4*>(x1.x);
        d0[0] = v0; d0[1] = v1; d1[0] = v2; d1[1] = v3;
    }
#elif IN_MODE == 1
    {
        FragA f;
        const uint4* p = reinterpret_cast<const uint4*>(in0 + pix * 16);
        uint4 v0 = p[0], v1 = p[1];
        if (!valid) { v0 = zero4; v1 = zero4; }
        uint4* d = reinterpret_cast<uint4*>(f.x);
        d[0] = v0; d[1] = v1;
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { zero(acc[nc]); load_b(b, w_in, nc, role); mma(acc[nc], f, b); }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            U32(x0)[j] = U32(acc[0])[j]; U32(x0)[4 + j] = U32(acc[1])[j];
            U32(x1)[j] = U32(acc[2])[j]; U32(x1)[4 + j] = U32(acc[3])[j];
        }
    }
#else
    {
        // x = nearest_up(value) * merge_sin + publish(skip) * merge_cos
        FragA s0, s1, u0, u1;
        const uint4* ps = reinterpret_cast<const uint4*>(in0 + pix * 32);
        const size_t half_pix = valid ? (size_t)(gy >> 1) * (W >> 1) + (gx >> 1) : 0;
        const uint4* pu = reinterpret_cast<const uint4*>(in1 + half_pix * 32);
        uint4 a0 = ps[0], a1 = ps[1], a2 = ps[2], a3 = ps[3];
        uint4 c0 = pu[0], c1 = pu[1], c2 = pu[2], c3 = pu[3];
        if (!valid) { a0 = a1 = a2 = a3 = zero4; c0 = c1 = c2 = c3 = zero4; }
        uint4* d;
        d = reinterpret_cast<uint4*>(s0.x); d[0] = a0; d[1] = a1;
        d = reinterpret_cast<uint4*>(s1.x); d[0] = a2; d[1] = a3;
        d = reinterpret_cast<uint4*>(u0.x); d[0] = c0; d[1] = c1;
        d = reinterpret_cast<uint4*>(u1.x); d[0] = c2; d[1] = c3;
        #pragma unroll
        for (int j = 0; j < 8; j++) { U32(s0)[j] = round4_pair(U32(s0)[j]); U32(s1)[j] = round4_pair(U32(s1)[j]); }
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { zero(acc[nc]); load_b(b, w_in, nc, role); mma(acc[nc], nc < 2 ? u0 : u1, b); }
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { load_b(b, w_in, 4 + nc, role); mma(acc[nc], nc < 2 ? s0 : s1, b); }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            U32(x0)[j] = U32(acc[0])[j]; U32(x0)[4 + j] = U32(acc[1])[j];
            U32(x1)[j] = U32(acc[2])[j]; U32(x1)[4 + j] = U32(acc[3])[j];
        }
    }
#endif

    // ---- feed-forward (streaming 32 hidden channels at a time) ------------------------------
    FragA y0, y1;
    {
        FragC y_acc[4];
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { zero(y_acc[nc]); load_b(b, d_ffn, nc, role); mma(y_acc[nc], nc < 2 ? x0 : x1, b); }
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) { zero(acc[j]); load_b(b, w1, (g * 4 + j) * 2, role); mma(acc[j], x0, b); }
            #pragma unroll
            for (int j = 0; j < 4; j++) { load_b(b, w1, (g * 4 + j) * 2 + 1, role); mma(acc[j], x1, b); }
            FragA h0, h1;
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                U32(h0)[m]     = round4_pair(gate_act_pair(U32(acc[0])[m]));
                U32(h0)[4 + m] = round4_pair(gate_act_pair(U32(acc[1])[m]));
                U32(h1)[m]     = round4_pair(gate_act_pair(U32(acc[2])[m]));
                U32(h1)[4 + m] = round4_pair(gate_act_pair(U32(acc[3])[m]));
            }
            #pragma unroll
            for (int nc = 0; nc < 4; nc++) { load_b(b, w2, nc * 8 + g * 2, role);     mma(y_acc[nc], h0, b); }
            #pragma unroll
            for (int nc = 0; nc < 4; nc++) { load_b(b, w2, nc * 8 + g * 2 + 1, role); mma(y_acc[nc], h1, b); }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            U32(y0)[j] = U32(y_acc[0])[j]; U32(y0)[4 + j] = U32(y_acc[1])[j];
            U32(y1)[j] = U32(y_acc[2])[j]; U32(y1)[4 + j] = U32(y_acc[3])[j];
        }
    }

    // ---- q, k, v (sequential: V -> sv, K -> sk, Q -> q0/q1; single __syncthreads) -----------
    FragA q0, q1;
    {
        // 1. V -> smem sv directly
        #pragma unroll
        for (int j = 0; j < 4; j++) { zero(acc[j]); load_b(b, w_qkv, (8 + j) * 2, role); mma(acc[j], y0, b); }
        #pragma unroll
        for (int j = 0; j < 4; j++) { load_b(b, w_qkv, (8 + j) * 2 + 1, role); mma(acc[j], y1, b); }
        unsigned long long* sv64 = reinterpret_cast<unsigned long long*>(sv);
        const int vbase = (t >> 4) * 128 + (t & 3) * 16 + ((t >> 2) & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned p0 = round4_pair(U32(acc[j])[0]), p1 = round4_pair(U32(acc[j])[1]);
            const unsigned p2 = round4_pair(U32(acc[j])[2]), p3 = round4_pair(U32(acc[j])[3]);
            const int a0 = j * 2, a1 = j * 2 + 1;
            sv64[(vbase + (a0 >> 1) * 512 + (a0 & 1) * 64) >> 2] = (unsigned long long)p0 | ((unsigned long long)p1 << 32);
            sv64[(vbase + (a1 >> 1) * 512 + (a1 & 1) * 64) >> 2] = (unsigned long long)p2 | ((unsigned long long)p3 << 32);
        }

        // 2. K -> normalize -> smem sk directly
        #pragma unroll
        for (int j = 0; j < 4; j++) { zero(acc[j]); load_b(b, w_qkv, (4 + j) * 2, role); mma(acc[j], y0, b); }
        #pragma unroll
        for (int j = 0; j < 4; j++) { load_b(b, w_qkv, (4 + j) * 2 + 1, role); mma(acc[j], y1, b); }
        {
            float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 f0 = __half22float2(u32_h2(U32(acc[j])[0]));
                float2 f1 = __half22float2(u32_h2(U32(acc[j])[1]));
                float2 f2 = __half22float2(u32_h2(U32(acc[j])[2]));
                float2 f3 = __half22float2(u32_h2(U32(acc[j])[3]));
                ks0 = fmaf(f0.x, f0.x, fmaf(f2.x, f2.x, ks0));
                ks1 = fmaf(f0.y, f0.y, fmaf(f2.y, f2.y, ks1));
                ks2 = fmaf(f1.x, f1.x, fmaf(f3.x, f3.x, ks2));
                ks3 = fmaf(f1.y, f1.y, fmaf(f3.y, f3.y, ks3));
            }
            const __half2 kr_h2 = __float2half2_rn(rsqrtf(fmaxf((ks0 + ks1) + (ks2 + ks3), COSINE_NORM_FLOOR)));
            unsigned short* sk16 = reinterpret_cast<unsigned short*>(sk);
            const int kbase = (t >> 3) * 256 + ((t >> 2) & 1) * 64 + (t & 3);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int m = 0; m < 4; m++) {
                    const unsigned pair = round4_pair(h2_bits(__hmul2(u32_h2(U32(acc[j])[m]), kr_h2)));
                    const int d = j * 8 + m * 2;
                    sk16[kbase + (d >> 4) * 128 + (d & 3) * 16 + ((d >> 2) & 3) * 4] = (unsigned short)(pair & 0xFFFFu);
                    sk16[kbase + ((d + 1) >> 4) * 128 + ((d + 1) & 3) * 16 + (((d + 1) >> 2) & 3) * 4] = (unsigned short)(pair >> 16);
                }
            }
        }

        // 3. Q -> normalize -> q0, q1 directly
        #pragma unroll
        for (int j = 0; j < 4; j++) { zero(acc[j]); load_b(b, w_qkv, j * 2, role); mma(acc[j], y0, b); }
        #pragma unroll
        for (int j = 0; j < 4; j++) { load_b(b, w_qkv, j * 2 + 1, role); mma(acc[j], y1, b); }
        {
            float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 f0 = __half22float2(u32_h2(U32(acc[j])[0]));
                float2 f1 = __half22float2(u32_h2(U32(acc[j])[1]));
                float2 f2 = __half22float2(u32_h2(U32(acc[j])[2]));
                float2 f3 = __half22float2(u32_h2(U32(acc[j])[3]));
                qs0 = fmaf(f0.x, f0.x, fmaf(f2.x, f2.x, qs0));
                qs1 = fmaf(f0.y, f0.y, fmaf(f2.y, f2.y, qs1));
                qs2 = fmaf(f1.x, f1.x, fmaf(f3.x, f3.x, qs2));
                qs3 = fmaf(f1.y, f1.y, fmaf(f3.y, f3.y, qs3));
            }
            const __half2 qr_h2 = __float2half2_rn(rsqrtf(fmaxf((qs0 + qs1) + (qs2 + qs3), COSINE_NORM_FLOOR)) * q_scale);
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                U32(q0)[m]     = round4_pair(h2_bits(__hmul2(u32_h2(U32(acc[0])[m]), qr_h2)));
                U32(q0)[4 + m] = round4_pair(h2_bits(__hmul2(u32_h2(U32(acc[1])[m]), qr_h2)));
                U32(q1)[m]     = round4_pair(h2_bits(__hmul2(u32_h2(U32(acc[2])[m]), qr_h2)));
                U32(q1)[4 + m] = round4_pair(h2_bits(__hmul2(u32_h2(U32(acc[3])[m]), qr_h2)));
            }
        }
    }
    __syncthreads();

    // ---- scores, in-place FP16x2 bit-affine soft-max ----------------------------------------
    FragA p[4];
    {
        __half2 tot0 = __float2half2_rn(0.0f), tot1 = tot0, tot2 = tot0, tot3 = tot0;
        #pragma unroll
        for (int g = 0; g < 2; g++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                *reinterpret_cast<uint4*>(acc[j].x) = *reinterpret_cast<const uint4*>(bias + t * 64 + (g * 4 + j) * 8);
                load_b(b, sk, (g * 4 + j) * 2, role); mma(acc[j], q0, b);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) { load_b(b, sk, (g * 4 + j) * 2 + 1, role); mma(acc[j], q1, b); }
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

    // ---- attention output, projection, residual -----------------------------------------------
    FragA at0, at1;
    #pragma unroll
    for (int nc = 0; nc < 4; nc++) zero(acc[nc]);
    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) { load_b(b, sv, nc * 4 + kc, role); mma(acc[nc], p[kc], b); }
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        U32(at0)[j] = round4_pair(U32(acc[0])[j]); U32(at0)[4 + j] = round4_pair(U32(acc[1])[j]);
        U32(at1)[j] = round4_pair(U32(acc[2])[j]); U32(at1)[4 + j] = round4_pair(U32(acc[3])[j]);
    }
    #pragma unroll
    for (int nc = 0; nc < 4; nc++) { zero(acc[nc]); load_b(b, d_attn, nc, role); mma(acc[nc], nc < 2 ? y0 : y1, b); }
    #pragma unroll
    for (int nc = 0; nc < 4; nc++) { load_b(b, w_proj, nc * 2, role); mma(acc[nc], at0, b); }
    #pragma unroll
    for (int nc = 0; nc < 4; nc++) { load_b(b, w_proj, nc * 2 + 1, role); mma(acc[nc], at1, b); }
    unsigned z[16];
    #pragma unroll
    for (int nc = 0; nc < 4; nc++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
#if OUT_MODE == 1
            z[nc * 4 + j] = round4_pair(U32(acc[nc])[j]);
#else
            z[nc * 4 + j] = U32(acc[nc])[j];
#endif
        }
    }

#if OUT_MODE == 2
    {
        FragA z0, z1;
        #pragma unroll
        for (int j = 0; j < 8; j++) { U32(z0)[j] = z[j]; U32(z1)[j] = z[8 + j]; }
        zero(acc[0]);
        load_b(b, w_out, 0, role); mma(acc[0], z0, b);
        load_b(b, w_out, 1, role); mma(acc[0], z1, b);
        if (valid) {
            unsigned* dst = reinterpret_cast<unsigned*>(out + pix * 4);
            dst[0] = U32(acc[0])[0]; dst[1] = U32(acc[0])[1];
        }
    }
#else
    if (valid) {
        uint4* dst = reinterpret_cast<uint4*>(out + pix * 32);
        dst[0] = make_uint4(z[0], z[1], z[2], z[3]);
        dst[1] = make_uint4(z[4], z[5], z[6], z[7]);
        dst[2] = make_uint4(z[8], z[9], z[10], z[11]);
        dst[3] = make_uint4(z[12], z[13], z[14], z[15]);
    }
#endif
}
