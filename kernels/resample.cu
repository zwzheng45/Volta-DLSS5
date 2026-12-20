// Element-wise transitions between the U-Net stages (one thread per pixel and 8-channel chunk).
#include "common.cuh"

#ifndef POOL_ROUND
#define POOL_ROUND 1
#endif

// out[Ho][Wo][C] = publish( avg2x2(in[Hi][Wi][C]) ), rows/columns past the input read as zero
// (the vendor pads the last encoder stage and the split stage to whole windows before pooling).
extern "C" __global__ void pool2(const half* __restrict__ in, half* __restrict__ out,
                                 int Hi, int Wi, int Ho, int Wo, int C)
{
    const int chunks = C >> 3;
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long pixel = id / chunks;
    const int cc = (int)(id % chunks);
    if (pixel >= (long long)Ho * Wo) return;
    const int oy = (int)(pixel / Wo), ox = (int)(pixel % Wo);
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int dy = 0; dy < 2; dy++) {
        #pragma unroll
        for (int dx = 0; dx < 2; dx++) {
            const int iy = oy * 2 + dy, ix = ox * 2 + dx;
            if (iy < Hi && ix < Wi) {
                const uint4 v = *reinterpret_cast<const uint4*>(in + ((size_t)iy * Wi + ix) * C + cc * 8);
                const half* h = reinterpret_cast<const half*>(&v);
                #pragma unroll
                for (int i = 0; i < 8; i++) s[i] += h2f(h[i]);
            }
        }
    }
    half r[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = f2h(s[i] * 0.25f);
    unsigned* u = reinterpret_cast<unsigned*>(r);
#if POOL_ROUND
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = round4_pair(u[j]);
#endif
    *reinterpret_cast<uint4*>(out + (size_t)pixel * C + cc * 8) = make_uint4(u[0], u[1], u[2], u[3]);
}

// out[H][W][C] = publish( low[y >> 1][x >> 1] + skip[y][x] * scale[c] )
extern "C" __global__ void up_merge(const half* __restrict__ low, const half* __restrict__ skip,
                                    const half* __restrict__ scale, half* __restrict__ out,
                                    int H, int W, int Wlow, int C)
{
    const int chunks = C >> 3;
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long pixel = id / chunks;
    const int cc = (int)(id % chunks);
    if (pixel >= (long long)H * W) return;
    const int y = (int)(pixel / W), x = (int)(pixel % W);
    const uint4 a = *reinterpret_cast<const uint4*>(low + ((size_t)(y >> 1) * Wlow + (x >> 1)) * C + cc * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(skip + (size_t)pixel * C + cc * 8);
    const uint4 c = *reinterpret_cast<const uint4*>(scale + cc * 8);
    const half* ha = reinterpret_cast<const half*>(&a);
    const half* hb = reinterpret_cast<const half*>(&b);
    const half* hc = reinterpret_cast<const half*>(&c);
    half r[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) r[i] = f2h(fmaf(h2f(hb[i]), h2f(hc[i]), h2f(ha[i])));
    unsigned* u = reinterpret_cast<unsigned*>(r);
    #pragma unroll
    for (int j = 0; j < 4; j++) u[j] = round4_pair(u[j]);
    *reinterpret_cast<uint4*>(out + (size_t)pixel * C + cc * 8) = make_uint4(u[0], u[1], u[2], u[3]);
}
