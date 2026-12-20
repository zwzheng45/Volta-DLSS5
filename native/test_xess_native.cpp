// Standalone WARP fixture. Build as a DLL (-ld3d12 -ldxgi), stage a copy at
// backend/volta_xess_backend.dll and load another as volta-dlss5.addon64 in
// an isolated test directory. Pass the provider HMODULE to test_xess_native.
// Test with or without [Volta] Native=1 in separate processes.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "test_xess.h"
#include "upscale_frame.h"
#include <dxgi1_4.h>
#include <wrl/client.h>
#define API extern "C" __declspec(dllexport)
#define CHECK(cond) do { if (!(cond)) return __LINE__; } while (0)
#define HR(call) CHECK(SUCCEEDED(call))

namespace {
using Microsoft::WRL::ComPtr;
using Execute = TestXeSS::Execute;
using Init = TestXeSS::Init;
struct Test {
    UpscaleFrame frame{};
    ID3D12Resource* replacement = nullptr;
    int begins = 0, ends = 0, calls = 0, result = 0;
    UINT reset = 0;
    BOOL success = FALSE;
};
constexpr auto read_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto write_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto src = D3D12_RESOURCE_STATE_COPY_SOURCE;
constexpr auto dst = D3D12_RESOURCE_STATE_COPY_DEST;
constexpr auto rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
}

API UINT64 WINAPI VoltaBeginUpscaleD3D12(const UpscaleFrame* f, ID3D12Resource** color)
{
    auto& t = *reinterpret_cast<Test*>(f->context);
    ++t.begins;
    t.frame = *f;
    *color = t.replacement;
    return f->context;
}
API void WINAPI VoltaEndUpscaleD3D12(UINT64 token, BOOL success)
{
    auto& t = *reinterpret_cast<Test*>(token);
    ++t.ends;
    t.success = success;
}
API int xessD3D12Init(Test*, const Init*) { return 0; }
API int xessDestroyContext(Test*) { return 0; }
API int xessD3D12Execute(Test* t, ID3D12GraphicsCommandList*, const Execute* p)
{
    ++t->calls;
    t->reset = p->reset;
    return t->result;
}

API int test_xess_native(HMODULE provider, BOOL enabled)
{
    auto init = reinterpret_cast<decltype(&xessD3D12Init)>(GetProcAddress(provider, "xessD3D12Init"));
    auto run = reinterpret_cast<decltype(&xessD3D12Execute)>(GetProcAddress(provider, "xessD3D12Execute"));
    auto close = reinterpret_cast<decltype(&xessDestroyContext)>(GetProcAddress(provider, "xessDestroyContext"));
    CHECK(init && run && close);
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter> warp;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HR(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    HR(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)));
    HR(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
    D3D12_COMMAND_QUEUE_DESC q{};
    HR(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
    HR(device->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&alloc)));
    HR(device->CreateCommandList(0, q.Type, alloc.Get(), nullptr, IID_PPV_ARGS(&list)));
    HR(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    // All textures are 4x4. Transfer each in a separate 1 KiB footprint.
    auto make = [&](ComPtr<ID3D12Resource>& r, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES state,
                    D3D12_HEAP_TYPE heap_type = D3D12_HEAP_TYPE_DEFAULT, bool uav = false) {
        const bool buffer = fmt == DXGI_FORMAT_UNKNOWN;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = heap_type;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = buffer ? D3D12_RESOURCE_DIMENSION_BUFFER : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Layout = buffer ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR : D3D12_TEXTURE_LAYOUT_UNKNOWN;
        d.Width = buffer ? 3072 : 4;
        d.Height = buffer ? 1 : 4;
        d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
        d.Format = fmt;
        if (uav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        return device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r));
    };
    ComPtr<ID3D12Resource> upload, readback, color, replacement, output, mv, mask, packed, bc;
    HR(make(upload, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_HEAP_TYPE_UPLOAD));
    HR(make(readback, DXGI_FORMAT_UNKNOWN, dst, D3D12_HEAP_TYPE_READBACK));
    HR(make(color, rgba, dst));
    HR(make(replacement, rgba, dst));
    HR(make(output, rgba, dst, D3D12_HEAP_TYPE_DEFAULT, true));
    HR(make(mv, DXGI_FORMAT_R16G16_FLOAT, read_state));
    HR(make(mask, DXGI_FORMAT_R8_UNORM, read_state));
    HR(make(packed, DXGI_FORMAT_R11G11B10_FLOAT, read_state));
    HR(make(bc, DXGI_FORMAT_BC1_UNORM, read_state));
    auto barrier = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER t{};
        t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        t.Transition = {r, 0, a, b};
        list->ResourceBarrier(1, &t);
    };
    auto transfer = [&](ID3D12Resource* r, UINT index, bool download = false) {
        D3D12_TEXTURE_COPY_LOCATION image{}, buffer{};
        image.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        image.pResource = r;
        buffer.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        buffer.pResource = download ? readback.Get() : upload.Get();
        buffer.PlacedFootprint = {1024ull * index, {rgba, 4, 4, 1, 256}};
        if (download) list->CopyTextureRegion(&buffer, 0, 0, 0, &image, nullptr);
        else list->CopyTextureRegion(&image, 0, 0, 0, &buffer, nullptr);
    };
    auto pixel = [](UINT i, UINT x, UINT y) { return 0xff001000u + 256 * i + 16 * y + x; };
    void* data = nullptr;
    HR(upload->Map(0, nullptr, &data));
    for (UINT i = 0; i < 3; ++i)
        for (UINT y = 0; y < 4; ++y)
            for (UINT x = 0; x < 4; ++x)
                static_cast<UINT*>(data)[256 * i + 64 * y + x] = pixel(i, x, y);
    upload->Unmap(0, nullptr);
    transfer(color.Get(), 0);
    transfer(replacement.Get(), 1);
    transfer(output.Get(), 2);
    barrier(color.Get(), dst, read_state);
    barrier(replacement.Get(), dst, read_state);
    barrier(output.Get(), dst, write_state);
    Init start{};
    start.output = {2, 2};
    start.flags = 1 | 8 | 64 | 128; // high-res jittered MV, responsive mask, LDR
    Test t;
    CHECK(!init(&t, &start));
    Execute p{};
    p.color = color.Get();
    p.output = output.Get();
    p.velocity = mv.Get();
    p.mask = mask.Get();
    p.width = p.height = 2;
    p.color_base = {1, 2};
    p.output_base = {2, 0};
    auto execute = [&] { return run(&t, list.Get(), &p); };
    CHECK(!execute() && t.begins == 1 && t.ends == 1 && t.success);
    CHECK(t.frame.route == NR_AUTO && t.frame.motion.texture == mv.Get() && t.frame.motion.reset);
    CHECK(t.frame.motion.scale_x == .5f && t.frame.motion.scale_y == .5f);
    CHECK(t.frame.output_state == write_state && t.frame.color_state == read_state);
    if (!enabled) {
        CHECK(t.calls == 1 && t.frame.backend == NR_XESS && !t.reset);
        HR(list->Close());
        return close(&t);
    }
    CHECK(!t.calls && t.frame.backend == NR_NATIVE);
    // A second non-overlapping output region must come from the pre-NR image.
    p.output_base = {0, 2};
    p.jitter_x = .25f;
    t.replacement = replacement.Get();
    CHECK(!execute() && !t.calls && !t.frame.motion.reset && t.frame.motion.bias_x == .125f);
    CHECK(t.frame.backend == NR_NATIVE && p.color == color.Get());
    t.replacement = nullptr;
    barrier(output.Get(), write_state, src);
    transfer(output.Get(), 0, true);
    barrier(output.Get(), src, write_state);
    // Real backend must receive reset even when its first attempt failed.
    p.width = 1;
    t.result = -4;
    CHECK(execute() == -4 && t.calls == 1 && t.reset && !p.reset && !t.success);
    CHECK(t.frame.backend == NR_XESS && t.frame.motion.reset);
    t.result = 0;
    CHECK(!execute() && t.calls == 2 && t.reset && t.frame.motion.reset);
    CHECK(!execute() && t.calls == 3 && !t.reset && !t.frame.motion.reset);
    p.width = 2;
    CHECK(!execute() && t.calls == 3 && t.frame.backend == NR_NATIVE && t.frame.motion.reset);
    p.color = packed.Get();
    CHECK(!execute() && t.calls == 4 && t.reset && t.frame.backend == NR_XESS);
    p.color = bc.Get();
    CHECK(!execute() && t.calls == 5 && !t.reset && t.frame.backend == NR_XESS);
    p.color = color.Get();
    p.output_base.x = UINT_MAX;
    CHECK(!execute() && t.calls == 6 && t.frame.backend == NR_XESS);
    p.output_base.x = 0;
    p.mask = nullptr;
    CHECK(!execute() && t.calls == 7 && t.frame.backend == NR_XESS);
    p.mask = mask.Get();
    CHECK(!execute() && t.calls == 7 && t.frame.backend == NR_NATIVE && t.frame.motion.reset);
    CHECK(!init(&t, &start));
    p.width = 1;
    CHECK(!execute() && t.calls == 8 && !t.reset && t.frame.motion.reset);
    CHECK(!close(&t) && t.begins == t.ends);
    HR(list->Close());
    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);
    HR(queue->Signal(fence.Get(), 1));
    HR(fence->SetEventOnCompletion(1, nullptr));
    CHECK(fence->GetCompletedValue() == 1);
    HR(readback->Map(0, nullptr, &data));
    bool match = true;
    for (UINT y = 0; y < 4; ++y) for (UINT x = 0; x < 4; ++x) {
        const UINT expected = y < 2 && x >= 2 ? pixel(0, x - 1, y + 2) :
                              y >= 2 && x < 2 ? pixel(1, x + 1, y) : pixel(2, x, y);
        match &= static_cast<UINT*>(data)[64 * y + x] == expected;
    }
    readback->Unmap(0, nullptr);
    CHECK(match);
    return 0;
}
