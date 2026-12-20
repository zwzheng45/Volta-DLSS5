// Standalone D3D12 regression for SceneApply. Build together with scene_apply.cpp
// using build_native.py's COMMON flags, -mconsole -ld3d12 -ldxgi. No window or CUDA.
// Pass --warp for the software adapter. The default adapter remains NVIDIA.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "scene_apply.h"
#include <dxgi1_4.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using Microsoft::WRL::ComPtr;
using Half = _Float16; // project toolchain: llvm-mingw
static_assert(sizeof(Half) == 2);

namespace {

void check(HRESULT hr, const char* what)
{
    if (FAILED(hr)) {
        std::fprintf(stderr, "%s: 0x%08lx\n", what, static_cast<unsigned long>(hr));
        throw std::runtime_error("D3D12 call failed");
    }
}

struct Gpu {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    UINT64 value = 0;
    SceneApply apply;

    explicit Gpu(bool warp)
    {
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> adapter;
            HRESULT hr = warp ? factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)) : factory->EnumAdapters1(i, &adapter);
            if (hr == DXGI_ERROR_NOT_FOUND) break;
            check(hr, "enumerate adapter");
            DXGI_ADAPTER_DESC1 desc{};
            check(adapter->GetDesc1(&desc), "GetDesc1");
            if (warp && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) throw std::runtime_error("expected a software adapter");
            if (!warp && desc.VendorId != 0x10de) continue;
            check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
            std::printf("D3D12 scene test on %ls\n", desc.Description);
            break;
        }
        if (!device) throw std::runtime_error(warp ? "no WARP adapter" : "no NVIDIA adapter");
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    }

    void submit(ID3D12GraphicsCommandList* list)
    {
        check(list->Close(), "Close");
        ID3D12CommandList* lists[] = {list};
        queue->ExecuteCommandLists(1, lists);
        check(queue->Signal(fence.Get(), ++value), "Signal");
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) throw std::runtime_error("CreateEvent");
        HRESULT hr = fence->SetEventOnCompletion(value, event);
        DWORD status = SUCCEEDED(hr) ? WaitForSingleObject(event, 30000) : WAIT_FAILED;
        CloseHandle(event);
        check(hr, "SetEventOnCompletion");
        check(device->GetDeviceRemovedReason(), "device removed");
        if (status != WAIT_OBJECT_0) throw std::runtime_error("GPU fence did not complete");
    }
};

// Each texture owns its upload or readback buffer until GPU completion. The
// test uses D3D12's footprints independently of SceneApply's packing code.
struct Texture {
    ComPtr<ID3D12Resource> image, staging;
    D3D12_TEXTURE_COPY_LOCATION texture{}, linear{};
    UINT64 row_bytes = 0;

    void transition(ID3D12GraphicsCommandList* list, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
    {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {image.Get(), 0, from, to};
        list->ResourceBarrier(1, &b);
    }

    Texture(Gpu& gpu, ID3D12GraphicsCommandList* list, DXGI_FORMAT format, UINT w, UINT h, const void* source = nullptr)
    {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = w;
        d.Height = h;
        d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
        d.Format = format;
        check(gpu.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d,
              source ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&image)), "image");
        texture.pResource = image.Get();
        texture.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        linear.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        UINT64 bytes = 0;
        gpu.device->GetCopyableFootprints(&d, 0, 1, 0, &linear.PlacedFootprint, nullptr, &row_bytes, &bytes);
        heap.Type = source ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK;
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = bytes;
        d.Height = 1;
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        check(gpu.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d,
              source ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&staging)), "staging");
        linear.pResource = staging.Get();
        if (!source) return;
        void* mapped = nullptr;
        const D3D12_RANGE empty{};
        check(staging->Map(0, &empty, &mapped), "upload Map");
        for (UINT y = 0; y < h; ++y)
            std::memcpy(static_cast<BYTE*>(mapped) + y * linear.PlacedFootprint.Footprint.RowPitch,
                        static_cast<const BYTE*>(source) + y * row_bytes, row_bytes);
        staging->Unmap(0, nullptr);
        list->CopyTextureRegion(&texture, 0, 0, 0, &linear, nullptr);
        transition(list, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    }

    void download(Gpu& gpu, ID3D12GraphicsCommandList* list, void* result)
    {
        transition(list, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyTextureRegion(&linear, 0, 0, 0, &texture, nullptr);
        transition(list, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        gpu.submit(list);
        void* mapped = nullptr;
        check(staging->Map(0, nullptr, &mapped), "readback Map");
        for (UINT y = 0; y < linear.PlacedFootprint.Footprint.Height; ++y)
            std::memcpy(static_cast<BYTE*>(result) + y * row_bytes,
                        static_cast<const BYTE*>(mapped) + y * linear.PlacedFootprint.Footprint.RowPitch, row_bytes);
        const D3D12_RANGE empty{};
        staging->Unmap(0, &empty);
    }
};

constexpr int W = 40, H = 18, DW = W / 2, DH = H / 2;

int offset_x(int x) { return (x / 2) % 2 ? 2 : -2; }

// A signed pattern with both high-frequency contrast and a ramp. Two-pixel
// motion moves one sample in delta space and reverses the red contrast.
int diff(int x, int y, int c)
{
    if (c == 0) return (x + y) % 2 ? 96 : -56;
    return c == 1 ? -45 + 2 * x : 20 + 4 * y;
}

double sample(int x, int y, int c)
{
    // At 2x magnification, pixel centres have separable weights 3/4 and 1/4.
    const int i = x / 2, j = y / 2;
    const int nx = std::clamp(i + (x % 2 ? 1 : -1), 0, DW - 1);
    const int ny = std::clamp(j + (y % 2 ? 1 : -1), 0, DH - 1);
    return (9 * diff(i, j, c) + 3 * diff(nx, j, c) + 3 * diff(i, ny, c) + diff(nx, ny, c)) / (16.0 * 511);
}

double linear_reference(double raw, double peak, double exposure, double delta)
{
    const double compression = peak <= .75 ? 1.0 : (1 - .25 * std::exp(-4 * (peak - .75))) / peak;
    const double light = std::max(0.0, raw) * compression / exposure;
    const double srgb = light <= .0031308 ? 12.92 * light : 1.055 * std::pow(light, 1 / 2.4) - .055;
    const double value = std::clamp(srgb + delta, 0.0, 1.0);
    const double decoded = value <= .04045 ? value / 12.92 : std::pow((value + .055) / 1.055, 2.4);
    return decoded * exposure / compression + std::min(0.0, raw);
}

// Build the three unsigned floating-point fields directly. Vary the low
// mantissa bits as well as the exponent, including subnormals and highlights.
// The reference never converts through binary16 or calls the shader's packer.
struct R11G11B10 {
    UINT word;

    static R11G11B10 pattern(UINT x, UINT y)
    {
        const UINT r = ((x % 3 ? 14u : 17u) << 6) | ((17 * x + 3 * y) & 63);
        const UINT g = ((y % 2 ? 13u : 0u) << 6) | ((5 * x + 11 * y) & 63);
        const UINT b = ((x % 2 ? 0u : 13u) << 5) | ((7 * x + 13 * y) & 31);
        return {r | (g << 11) | (b << 22)};
    }

    double operator[](int channel) const
    {
        const int bits = channel == 2 ? 5 : 6;
        const UINT field = word >> (11 * channel);
        const int exponent = (field >> bits) & 31;
        if (exponent == 31) return std::numeric_limits<double>::infinity();
        const int fraction = field & ((1u << bits) - 1);
        const int significand = fraction + (exponent ? 1 << bits : 0);
        return std::ldexp(double(significand), std::max(1, exponent) - 15 - bits);
    }

    static double step(double value, int channel)
    {
        if (value == 0) return 0; // a clamped black channel must stay black
        return std::ldexp(1., std::max(-14, std::ilogb(value)) - (channel == 2 ? 5 : 6));
    }
};
static_assert(sizeof(R11G11B10) == 4);

template<class T, class M>
bool run(Gpu& gpu, bool split, bool inverted, float exposure)
{
    constexpr bool packed_hdr = std::is_same_v<T, R11G11B10>;
    constexpr bool hdr = std::is_same_v<T, Half> || packed_hdr;
    using Pixel = std::conditional_t<packed_hdr, R11G11B10, std::array<T, 4>>;
    std::array<Pixel, W * H> pixels{}, output{};
    std::array<float, W * H> z{}, old_z{};
    std::array<UINT, DW * DH> delta{};
    std::array<std::array<M, 2>, (DW + 2) * (DH + 2)> vectors{};
    vectors.fill({M(128), M(128)}); // the border is outside the active motion rectangle
    for (int y = 0; y < DH; ++y) for (int x = 0; x < DW; ++x) {
        vectors[(y + 1) * (DW + 2) + x + 1] = {M(offset_x(x * 2) + 1), M(1)};
        auto& d = delta[y * DW + x];
        for (int c = 0; c < 3; ++c) d |= UINT(512 + diff(x, y, c)) << (10 * c);
    }
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        int i = y * W + x;
        if constexpr (packed_hdr)
            pixels[i] = R11G11B10::pattern(x, y);
        else if constexpr (hdr)
            pixels[i] = {T(x % 3 ? .5 : 4), T(y % 2 ? .25 : .001), T(x % 2 ? -.125 : .375), T((i % 31) / 32.f)};
        else
            pixels[i] = {T(72 + x), T(12 + y), T(245 - x), T(i % 256)};
        // Difference .045 fails the 10% inverse-Z test. Difference .013
        // passes only if the supplied depth bias (1/64) is taken into account.
        const float old = x % 8 == 0 ? .08f : x % 8 == 1 ? .112f : .125f;
        z[i] = inverted ? .125f : .875f;
        old_z[i] = inverted ? old : 1 - old;
    }

    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> commands;
    check(gpu.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "allocator");
    check(gpu.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&commands)), "list");
    auto* list = commands.Get();
    const auto format = packed_hdr ? DXGI_FORMAT_R11G11B10_FLOAT : hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    Texture scene(gpu, list, format, W, H, pixels.data()), result(gpu, list, format, W, H);
    Texture packed(gpu, list, DXGI_FORMAT_R10G10B10A2_UNORM, DW, DH, delta.data());
    Texture mv(gpu, list, sizeof(M) == 2 ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R32G32_FLOAT, DW + 2, DH + 2, vectors.data());
    Texture depth(gpu, list, DXGI_FORMAT_R32_FLOAT, W, H, z.data()), previous(gpu, list, DXGI_FORMAT_R32_FLOAT, W, H, old_z.data());
    BridgeMotion motion{mv.image.Get(), D3D12_RESOURCE_STATE_COMMON, 1, 1, DW, DH, 1.f / W, 1.f / H, -1.f / W, 1.f / H};
    motion.depth = depth.image.Get();
    motion.depth_bias = 1.f / 64;
    motion.depth_inverted = inverted;
    auto record = [&](float pre_exposure) {
        return gpu.apply.record(list, scene.image.Get(), result.image.Get(), packed.image.Get(), motion, previous.image.Get(), pre_exposure, split);
    };
    if (hdr && record(0)) throw std::runtime_error("accepted zero pre-exposure");
    if (!record(exposure)) throw std::runtime_error("SceneApply::record rejected valid textures");
    result.download(gpu, list, output.data());

    int skipped = 0, outside = 0, depth_rejected = 0, applied = 0, errors = 0;
    double max_error = 0;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const auto& src = pixels[y * W + x];
        const auto& dst = output[y * W + x];
        const int px = x + offset_x(x), py = y + 2;
        if (split && x < W / 2) ++skipped;
        else if (px < 0 || px >= W || py >= H) ++outside;
        else if (px % 8 == 0) ++depth_rejected;
        else {
            ++applied;
            if constexpr (!packed_hdr)
                if (std::memcmp(&src[3], &dst[3], sizeof(T))) ++errors;
            const double peak = std::max({double(src[0]), double(src[1]), double(src[2])}) / exposure;
            for (int c = 0; c < 3; ++c) {
                const double d = sample(px, py, c);
                const double wanted = hdr ? linear_reference(src[c], peak, exposure, d) :
                                            std::round(std::clamp(double(src[c]) + 255 * d, 0., 255.));
                const double error = std::abs(double(dst[c]) - wanted);
                max_error = std::max(max_error, error);
                // At most one representable step per floating-point channel.
                const double tolerance = packed_hdr ? R11G11B10::step(wanted, c) :
                                         hdr ? std::max(1.e-6, .001 * std::abs(wanted)) : 0;
                if (!(error <= tolerance) && ++errors <= 4)
                    std::fprintf(stderr, "pixel (%d,%d) channel %d: got %.7g, expected %.7g\n", x, y, c, double(dst[c]), wanted);
            }
            continue;
        }
        if (std::memcmp(&src, &dst, sizeof(Pixel)) && ++errors <= 4)
            std::fprintf(stderr, "rejected pixel (%d,%d) was not preserved\n", x, y);
    }
    std::printf("%s RG%uF motion, exposure %.3g, %s Z: applied %d, split %d, outside %d, depth rejected %d, max error %.7g, errors %d\n",
                packed_hdr ? "R11G11B10F" : hdr ? "RGBA16F" : "RGBA8", unsigned(8 * sizeof(M)), double(exposure), inverted ? "reversed" : "normal",
                applied, skipped, outside, depth_rejected, max_error, errors);
    return !errors && applied && outside && depth_rejected && (split ? skipped == W * H / 2 : !skipped);
}

// A 48-pixel foreground strip moves right by 12 pixels. Its previous NR
// correction is red only, sampled at 1/3 scene resolution on both axes.
// The exposed strip needs history rejection. The stationary background just
// to its left must also reject *neighbouring* foreground delta samples.
bool moving_edge(Gpu& gpu, bool hdr, bool depth, int left, bool high_contrast = false)
{
    constexpr int w = 192, h = 108, dw = w / 3, dh = h / 3, shift = 12, size = 48;
    constexpr UINT zero = 512u | (512u << 10) | (512u << 20) | (3u << 30);
    auto old = [&](int x) { return x >= left && x < left + size; };
    auto now = [&](int x) { return old(x - shift); };
    // Powers of two have an exact representation in all three R11G11B10
    // channels. Change pre-exposure by 4x without changing scene radiance.
    const bool change_exposure = hdr && high_contrast;
    const float exposure = change_exposure ? 2.f : 1.f;
    const float previous_exposure = change_exposure ? .5f : 1.f;
    auto gray = [&](bool fg, float scale) -> UINT {
        if (!hdr) return fg ? 0x9d808080u : high_contrast ? 0x6b101010u : 0x6b404040u;
        const float light = fg ? .25f : high_contrast ? .015625f : .125f;
        const UINT exponent = UINT(std::ilogb(light * scale) + 15);
        return (exponent << 6) | (exponent << 17) | (exponent << 27);
    };
    std::vector<UINT> current(w * h), previous(w * h), output(w * h), delta(dw * dh);
    std::vector<float> z(w * h), old_z(w * h);
    std::vector<std::array<Half, 2>> vectors(w * h);
    for (int i = 0; i < w * h; ++i) {
        const int x = i % w;
        current[i] = gray(now(x), exposure);
        previous[i] = gray(old(x), previous_exposure); // original colour, never the enhanced output
        z[i] = now(x) ? .2f : .8f;
        old_z[i] = old(x) ? .2f : .8f;
        vectors[i] = {Half(now(x) ? -shift : 0), Half(0)};
    }
    for (int i = 0; i < dw * dh; ++i)
        delta[i] = zero + (old(3 * (i % dw) + 1) ? 96 : 0);

    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> commands;
    check(gpu.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "allocator");
    check(gpu.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&commands)), "list");
    auto* list = commands.Get();
    const auto format = hdr ? DXGI_FORMAT_R11G11B10_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    Texture scene(gpu, list, format, w, h, current.data()), history(gpu, list, format, w, h, previous.data());
    Texture result(gpu, list, format, w, h);
    Texture packed(gpu, list, DXGI_FORMAT_R10G10B10A2_UNORM, dw, dh, delta.data());
    Texture mv(gpu, list, DXGI_FORMAT_R16G16_FLOAT, w, h, vectors.data());
    Texture current_z(gpu, list, DXGI_FORMAT_R32_FLOAT, w, h, z.data());
    Texture previous_z(gpu, list, DXGI_FORMAT_R32_FLOAT, w, h, old_z.data());
    BridgeMotion motion{mv.image.Get(), D3D12_RESOURCE_STATE_COMMON, 0, 0, w, h, 1.f / w, 1.f / h};
    if (depth) {
        motion.depth = current_z.image.Get();
        motion.depth_width = w;
        motion.depth_height = h;
    }
    auto record = [&](float old_exposure) {
        return gpu.apply.record(list, scene.image.Get(), result.image.Get(), packed.image.Get(), motion,
                                depth ? previous_z.image.Get() : nullptr, exposure, false, history.image.Get(), old_exposure);
    };
    if (change_exposure && (record(0.f) || record(std::numeric_limits<float>::quiet_NaN()) ||
                            record(std::numeric_limits<float>::infinity())))
        throw std::runtime_error("accepted invalid previous pre-exposure");
    if (!record(previous_exposure)) throw std::runtime_error("SceneApply rejected moving foreground");
    result.download(gpu, list, output.data());

    const double expected = hdr ? linear_reference(.25 * exposure, .25, exposure, 96. / 511) :
                                  std::round(128 + 255 * 96. / 511);
    const double tolerance = hdr ? R11G11B10::step(expected, 0) : 0;
    const UINT red_mask = hdr ? 2047u : 255u;
    auto red = [hdr](UINT word) { return hdr ? R11G11B10{word}[0] : double(word & 255); };
    int revealed = 0, stationary = 0, interior = 0, edge = 0;
    for (int i = 0; i < w * h; ++i) {
        const int x = i % w;
        if (!now(x)) {
            // Exact equality also checks alpha and the two untouched channels.
            if (output[i] != current[i]) ++(old(x) ? revealed : stationary);
            continue;
        }
        const bool inside = x >= left + shift + 3 && x < left + shift + size - 3;
        const double value = red(output[i]);
        // Silhouette coverage can attenuate the correction. Inside the
        // object every contributing sample must give full strength.
        if (((current[i] ^ output[i]) & ~red_mask) || !(value >= red(current[i]) && value <= expected + tolerance) ||
            (inside && std::abs(value - expected) > tolerance))
            ++(inside ? interior : edge);
    }
    std::printf("%s moving edge left=%d depth=%d contrast=%s exposure %.2g->%.2g errors: "
                "revealed %d/%d, stationary %d/%d, interior %d/%d, edge %d/%d\n",
                hdr ? "R11G11B10F" : "RGBA8", left, int(depth), high_contrast ? "high" : "normal",
                double(previous_exposure), double(exposure), revealed, shift * h, stationary, (w - size - shift) * h,
                interior, (size - 6) * h, edge, 6 * h);
    return !revealed && !stationary && !interior && !edge;
}

} // namespace

int wmain(int argc, wchar_t** argv)
{
    try {
        const bool warp = argc == 2 && !std::wcscmp(argv[1], L"--warp");
        if (argc != 1 && !warp) throw std::runtime_error("usage: test_scene_apply [--warp]");
        Gpu gpu(warp);
        bool ok = run<Half, Half>(gpu, false, true, 2.5f);
        ok &= run<Half, float>(gpu, true, false, .5f);
        ok &= run<BYTE, float>(gpu, false, false, 1.f);
        ok &= run<BYTE, Half>(gpu, true, true, 1.f);
        ok &= run<R11G11B10, Half>(gpu, false, true, 2.5f);
        ok &= run<R11G11B10, float>(gpu, true, false, .5f);
        for (bool hdr : {false, true}) {
            for (int left : {48, 49}) // aligned to a delta cell, then shifted by one scene pixel
                for (bool depth : {false, true})
                    ok &= moving_edge(gpu, hdr, depth, left);
            ok &= moving_edge(gpu, hdr, false, 49, true);
        }
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SceneApply test failed: %s\n", error.what());
        return 1;
    }
}
