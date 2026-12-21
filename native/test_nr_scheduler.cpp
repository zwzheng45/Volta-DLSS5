// Force two deterministic interleavings between the game's recording and Present.
// WARP only. No swap chain, window, CUDA runtime or timing-dependent worker sleeps.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "nr_scheduler.h"
#include <dxgi1_4.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>

extern "C" UINT64 WINAPI VoltaBeginUpscaleD3D12(const UpscaleFrame*, ID3D12Resource**);
extern "C" void WINAPI VoltaEndUpscaleD3D12(UINT64, BOOL);

namespace {
using Microsoft::WRL::ComPtr;
using namespace NrScheduler;
constexpr auto dst = D3D12_RESOURCE_STATE_COPY_DEST;
constexpr auto src = D3D12_RESOURCE_STATE_COPY_SOURCE;
constexpr auto read_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto common = D3D12_RESOURCE_STATE_COMMON;
constexpr UINT base = 0xff808080u;

void require(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}
void check(HRESULT hr)
{
    if (FAILED(hr)) {
        std::fprintf(stderr, "HRESULT 0x%08lx\n", static_cast<unsigned long>(hr));
        throw std::runtime_error("WARP call failed");
    }
}

// Observe the last release of a texture without keeping the texture alive.
struct Witness final : IUnknown {
    std::atomic<ULONG> refs{1};
    std::shared_ptr<int> alive = std::make_shared<int>();
    HRESULT WINAPI QueryInterface(REFIID id, void** out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (id != __uuidof(IUnknown)) return E_NOINTERFACE;
        *out = this; AddRef(); return S_OK;
    }
    ULONG WINAPI AddRef() override { return ++refs; }
    ULONG WINAPI Release() override {
        ULONG left = --refs;
        if (!left) delete this;
        return left;
    }
    static std::weak_ptr<int> watch(ID3D12Resource* image) {
        constexpr GUID tag{0x36ec8c53,0x02e1,0x487b,{0xb8,0x70,0x52,0xbb,0x7f,0x69,0x49,0x73}};
        auto* witness = new Witness;
        const std::weak_ptr<int> result = witness->alive;
        auto hr = image->SetPrivateDataInterface(tag, witness);
        witness->Release();
        check(hr);
        return result;
    }
};

struct Test {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12Resource> upload, readback, output, motion, plus, minus;
    UINT64 serial = 0, token = 0;

    ComPtr<ID3D12Resource> resource(DXGI_FORMAT format, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT,
                                    UINT64 bytes = 2048)
    {
        const bool buffer = format == DXGI_FORMAT_UNKNOWN;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = type;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = buffer ? D3D12_RESOURCE_DIMENSION_BUFFER : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Layout = buffer ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR : D3D12_TEXTURE_LAYOUT_UNKNOWN;
        d.Width = buffer ? bytes : 1;
        d.Height = d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
        d.Format = format;
        ComPtr<ID3D12Resource> result;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d,
              type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : dst, nullptr, IID_PPV_ARGS(&result)));
        return result;
    }

    void barrier(ID3D12Resource* image, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after, UINT plane = 0)
    {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {image, plane, before, after};
        list->ResourceBarrier(1, &b);
    }

    // Four one-pixel footprints, each at a separate D3D12 placement alignment.
    void copy(ID3D12Resource* image, UINT index, bool download = false)
    {
        D3D12_TEXTURE_COPY_LOCATION texture{}, buffer{};
        texture.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        texture.pResource = image;
        buffer.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        buffer.pResource = download ? readback.Get() : upload.Get();
        buffer.PlacedFootprint = {512ull * index, {image->GetDesc().Format, 1, 1, 1, 256}};
        if (download) list->CopyTextureRegion(&buffer, 0, 0, 0, &texture, nullptr);
        else list->CopyTextureRegion(&texture, 0, 0, 0, &buffer, nullptr);
    }

    Test()
    {
        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter> warp;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        check(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)));
        check(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
        D3D12_COMMAND_QUEUE_DESC q{};
        q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        check(device->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&alloc)));
        check(device->CreateCommandList(0, q.Type, alloc.Get(), nullptr, IID_PPV_ARGS(&list)));
        upload = resource(DXGI_FORMAT_UNKNOWN, D3D12_HEAP_TYPE_UPLOAD);
        readback = resource(DXGI_FORMAT_UNKNOWN, D3D12_HEAP_TYPE_READBACK);
        output = resource(DXGI_FORMAT_R8G8B8A8_UNORM);
        motion = resource(DXGI_FORMAT_R16G16_FLOAT);
        plus = resource(DXGI_FORMAT_R10G10B10A2_UNORM);
        minus = resource(DXGI_FORMAT_R10G10B10A2_UNORM);
        void* data = nullptr;
        check(upload->Map(0, nullptr, &data));
        auto* p = static_cast<UINT*>(data);
        constexpr UINT zero = 512u | (512u << 10) | (512u << 20) | (3u << 30);
        p[0] = base;
        p[128] = 0;
        p[256] = zero + 64;
        p[384] = zero - 64;
        upload->Unmap(0, nullptr);
        copy(motion.Get(), 1);
        copy(plus.Get(), 2);
        copy(minus.Get(), 3);
        barrier(motion.Get(), dst, read_state);
        barrier(plus.Get(), dst, common);
        barrier(minus.Get(), dst, common);
        configure(queue.Get(), NR_AUTO, NR_POST, false, true, false);
    }
    ~Test() { detach(); }

    void reset_list()
    {
        if (serial) {
            discarded(list.Get());
            check(alloc->Reset());
            check(list->Reset(alloc.Get(), nullptr));
        }
    }

    ID3D12Resource* begin(ID3D12Resource* depth = nullptr, UINT width = 0, UINT height = 0, bool expect_pre = false,
                         int route = NR_DLSS, int backend = NR_FSR)
    {
        reset_list();
        copy(output.Get(), 0);
        barrier(output.Get(), dst, read_state);
        UpscaleFrame f{};
        f.list = list.Get();
        f.context = 42;
        f.route = route;
        f.backend = backend;
        f.color = output.Get(); // also a valid pre-upscale input for the stage-switch test
        f.output = output.Get();
        f.output_state = read_state;
        f.width = f.height = f.out_width = f.out_height = 1;
        f.motion = {motion.Get(), read_state, 0, 0, 1, 1};
        f.motion.depth = depth;
        f.motion.depth_width = width;
        f.motion.depth_height = height;
        f.motion.depth_inverted = depth != nullptr;
        f.motion.depth_bias = depth ? 0.01f : 0.0f;
        ID3D12Resource* replacement = nullptr;
        UINT64 next = VoltaBeginUpscaleD3D12(&f, &replacement);
        require(bool(replacement) == expect_pre && next == token + 1, "unexpected substitution or token");
        token = next;
        return replacement;
    }

    void submit(bool tracked)
    {
        check(list->Close());
        if (tracked) submitted(queue.Get(), list.Get());
        ID3D12CommandList* lists[]{list.Get()};
        queue->ExecuteCommandLists(1, lists);
        drain();
    }

    void drain()
    {
        check(queue->Signal(fence.Get(), ++serial));
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        require(event != nullptr, "CreateEventW failed");
        const HRESULT hr = fence->SetEventOnCompletion(serial, event);
        const DWORD result = SUCCEEDED(hr) ? WaitForSingleObject(event, 10000) : WAIT_FAILED;
        CloseHandle(event);
        check(hr);
        require(result == WAIT_OBJECT_0, "WARP queue did not retire");
        check(device->GetDeviceRemovedReason());
    }

    void end(UINT expected)
    {
        VoltaEndUpscaleD3D12(token, TRUE);
        barrier(output.Get(), read_state, src);
        copy(output.Get(), 0, true);
        barrier(output.Get(), src, dst);
        submit(true);
        void* data = nullptr;
        check(readback->Map(0, nullptr, &data));
        const UINT actual = *static_cast<UINT*>(data);
        readback->Unmap(0, nullptr);
        require(actual == expected, "wrong projected pixel (stale delta or missing recovery)");
    }

    ScheduledFrame consume(bool capture, bool applied)
    {
        auto f = take(queue.Get());
        require(f.token == token && !f.failed && !f.ambiguous, "wrong Present packet");
        require(bool(f.scene) == capture && bool(f.vectors.texture) == capture, "snapshot lost");
        require(f.applied == applied && f.delta_source == (applied ? token - 1 : 0), "wrong projection or delta source");
        if (capture) {
            require(f.stage == NR_POST && f.vectors.motion.reset == !applied, "wrong seed state");
            require(f.scene != output && f.vectors.texture != motion && f.vectors.motion.texture == f.vectors.texture.Get(),
                    "snapshot is not private");
        }
        return f;
    }

    void auto_without_depth()
    {
        begin(); end(base);
        auto f = take(queue.Get());
        require(f.token == token && !f.failed && !f.ambiguous && !f.scene && !f.applied && !f.delta_source &&
                !f.vectors.depth && !f.vectors.motion.depth &&
                f.vectors.texture && f.vectors.texture != motion && f.vectors.motion.texture == f.vectors.texture.Get(),
                "Auto without depth must retain only motion");
        finish(f, nullptr);
    }

    void depth_case(DXGI_FORMAT format, UINT width, UINT height, UINT active_w, UINT active_h)
    {
        constexpr auto write = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = width; d.Height = height;
        d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
        d.Format = format;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        ComPtr<ID3D12Resource> image;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, write, nullptr, IID_PPV_ARGS(&image)));
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        hd.NumDescriptors = 1;
        ComPtr<ID3D12DescriptorHeap> descriptors;
        check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&descriptors)));
        const auto view = descriptors->GetCPUDescriptorHandleForHeapStart();
        D3D12_DEPTH_STENCIL_VIEW_DESC vd{};
        vd.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        vd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        device->CreateDepthStencilView(image.Get(), &vd, view);

        // Different values in every row, plus a sentinel around the active area.
        reset_list();
        const auto flags = D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL;
        list->ClearDepthStencilView(view, flags, 1.0f, 0xf3, 0, nullptr);
        for (UINT y = 0; y < active_h; ++y) {
            D3D12_RECT rect{0, LONG(y), LONG(active_w), LONG(y + 1)};
            list->ClearDepthStencilView(view, flags, float(y + 1) / 64.f, BYTE(11 + y), 1, &rect);
        }
        barrier(image.Get(), write, read_state);
        submit(false);

        begin(image.Get(), active_w, active_h); end(base);
        auto first = consume(true, false);
        finish(first, plus.Get());
        begin(image.Get(), active_w, active_h); end(base + 32);
        auto second = consume(true, true);
        const auto& z = second.vectors.depth;
        const auto& m = second.vectors.motion;
        require(z && first.vectors.depth && z != image && z != first.vectors.depth && m.depth == z.Get() &&
                m.depth_width == active_w && m.depth_height == active_h && m.depth_inverted && m.depth_bias == 0.01f,
                "missing private depth or wrong metadata");
        const auto zd = z->GetDesc();
        require(zd.Format == DXGI_FORMAT_R32_FLOAT && zd.Flags == D3D12_RESOURCE_FLAG_NONE &&
                zd.Width == active_w && zd.Height == active_h, "wrong private depth layout");

        reset_list();
        auto download = [&](ID3D12Resource* tex, UINT plane, D3D12_RESOURCE_STATES state, UINT& pitch) {
            const auto desc = tex->GetDesc();
            D3D12_TEXTURE_COPY_LOCATION from{}, to{};
            from.pResource = tex;
            from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            from.SubresourceIndex = plane;
            to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            UINT64 bytes = 0;
            device->GetCopyableFootprints(&desc, plane, 1, 0, &to.PlacedFootprint, nullptr, nullptr, &bytes);
            pitch = to.PlacedFootprint.Footprint.RowPitch;
            auto buffer = resource(DXGI_FORMAT_UNKNOWN, D3D12_HEAP_TYPE_READBACK, bytes);
            to.pResource = buffer.Get();
            barrier(tex, state, src, plane);
            list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            barrier(tex, src, state, plane);
            return buffer;
        };
        UINT zp, op, sp;
        auto depth = download(z.Get(), 0, common, zp);
        auto original = download(image.Get(), 0, read_state, op);
        auto stencil = download(image.Get(), 1, write, sp);
        submit(false);
        finish(second, plus.Get());
        void *depth_data = nullptr, *original_data = nullptr, *stencil_data = nullptr;
        check(depth->Map(0, nullptr, &depth_data));
        check(original->Map(0, nullptr, &original_data));
        check(stencil->Map(0, nullptr, &stencil_data));
        for (UINT y = 0; y < height; ++y) for (UINT x = 0; x < width; ++x) {
            const bool active = x < active_w && y < active_h;
            const float expected = active ? float(y + 1) / 64.f : 1.0f;
            if (active)
                require(static_cast<float*>(depth_data)[y * (zp / 4) + x] == expected, "bad depth plane");
            require(static_cast<float*>(original_data)[y * (op / 4) + x] == expected, "source depth modified");
            require(static_cast<BYTE*>(stencil_data)[y * sp + x] == (active ? 11 + y : 0xf3), "stencil modified");
        }
        stencil->Unmap(0, nullptr);
        original->Unmap(0, nullptr);
        depth->Unmap(0, nullptr);
        if (format == DXGI_FORMAT_R32G8X24_TYPELESS) {
            auto_overlap(image.Get(), active_w, active_h);
            switch_input(image.Get(), active_w, active_h);
        } else if (active_w != width) {
            // Check actual output pixels as well as scheduler flags. Alternate the
            // delta so replaying a stale correction across a gap cannot pass.
            bool prior = true;
            bool positive = true;
            for (bool with_depth : {false, true, true, false, false, true, true}) {
                if (with_depth) begin(image.Get(), active_w, active_h);
                else begin();
                end(positive ? base + 32 : base - 32);
                auto current = consume(true, true);
                require(current.depth_test == (prior && with_depth) &&
                        bool(current.vectors.depth) == with_depth, "stale or missing depth after a gap");
                positive = !positive;
                finish(current, positive ? plus.Get() : minus.Get());
                prior = with_depth;
            }
            // A different backend with the same context must still qualify from scratch.
            begin(nullptr, 0, 0, false, NR_DLSS, NR_XESS); end(base);
            auto switched = take(queue.Get());
            require(switched.vectors.texture && !switched.scene && !switched.applied &&
                    !switched.failed, "new backend inherited depthless scene eligibility");
            finish(switched, nullptr);
            std::puts("PASS: Auto keeps every projected pixel across depth gaps, resets on backend switch");
        }
    }

    void run()
    {
        for (int i = 0; i < 2; ++i) {
            begin(); end(base);
            finish(consume(false, false), nullptr);
        }
        begin(); end(base);
        finish(consume(true, false), plus.Get());

        // First overlap submits the next list before finish. Second overlap is
        // still inside the adapter at finish. Neither may consume a stale delta.
        for (int i = 0; i < 2; ++i) {
            begin(); end(i ? base - 32 : base + 32);
            auto current = consume(true, true);
            begin();
            if (!i) end(base);
            finish(current, i ? minus.Get() : plus.Get());
            if (i) end(base);
            auto next = consume(true, false);
            require(current.scene != next.scene && current.vectors.texture != next.vectors.texture,
                    "presenting slot overwritten");
            finish(next, i ? plus.Get() : minus.Get());
        }
        begin(); end(base + 32);
        finish(consume(true, true), nullptr);
        begin(); end(base);
        finish(consume(true, false), nullptr);

        // Leave three recordings unsubmitted. With only one slot left the
        // next Begin must skip its snapshot, even if the presenting slot's
        // previous fence has already completed. A normal round-robin run
        // would not catch a missing check for this slot.
        ComPtr<ID3D12CommandAllocator> held_alloc[3];
        ComPtr<ID3D12GraphicsCommandList> held_list[3];
        for (int i = 0; i < 3; ++i) {
            begin();
            VoltaEndUpscaleD3D12(token, TRUE);
            check(list->Close());
            auto late = take(queue.Get());
            require(late.token == token && late.failed && !late.scene && !late.vectors.texture,
                    "unsubmitted recording exposed a snapshot");
            finish(late, nullptr);
            held_alloc[i] = std::move(alloc);
            held_list[i] = std::move(list);
            check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
            check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)));
            check(list->Close());
            for (int j = 0; j < 2; ++j) {
                begin(); end(base);
                finish(consume(false, false), nullptr);
            }
        }
        begin(); end(base);
        auto last = consume(true, false);
        begin(); end(base);
        finish(last, plus.Get());
        finish(consume(false, false), nullptr);
        for (auto& held : held_list) discarded(held.Get());
        begin(); end(base);
        finish(consume(true, false), nullptr);

        configure(queue.Get(), NR_AUTO, NR_AUTOPOS, false, true, false);
        auto_without_depth();
        // Plane 0 and the private R32 texture may have different row pitches.
        // Wrap the four slots and grow previously used staging buffers.
        depth_case(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 43, 9, 43, 9);
        depth_case(DXGI_FORMAT_R32G8X24_TYPELESS, 67, 13, 49, 11);
        depth_case(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 137, 19, 111, 17);
        auto_without_depth();

        // The overlay edits the position while a worker is inside the upscaler.
        configure(queue.Get(), NR_AUTO, NR_PRE, false, true, false);
        begin();
        configure(queue.Get(), NR_AUTO, NR_POST, false, true, false);
        end(base);
        const auto interrupted = take(queue.Get());
        require(interrupted.failed && !interrupted.scene && !interrupted.applied &&
                interrupted.stage == NR_PRE, "mid-recording switch reused the pre-upscale slot");
        finish(interrupted, plus.Get());
        for (int i = 0; i < 2; ++i) {
            begin(); end(base);
            finish(consume(false, false), nullptr);
        }
        begin(); end(base);
        finish(consume(true, false), minus.Get());
        begin(); end(base - 32);
        finish(consume(true, true), plus.Get());

        // A late projection has recorded reads of the previous scene AND the
        // bridge delta. A free destination slot must not allow either to change.
        begin();
        VoltaEndUpscaleD3D12(token, TRUE);
        check(list->Close());
        auto pending = take(queue.Get());
        require(pending.failed && pending.delta_source == token - 1 && !pending.applied,
                "missing unsubmitted projection");
        auto pending_alloc = std::move(alloc);
        auto pending_list = std::move(list);
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)));
        check(list->Close());
        for (int i = 0; i < 4; ++i) {
            begin(); end(base);
            finish(consume(false, false), nullptr);
        }
        discarded(pending_list.Get());
        begin(); end(base);
        finish(consume(true, false), nullptr);
    }

    void auto_overlap(ID3D12Resource* image, UINT w, UINT h)
    {
        // Start with a valid published delta. Each following list is submitted
        // before Present can publish its predecessor's result. The third list
        // is already recorded when the second missed publication is detected.
        begin(image, w, h); end(base + 32);
        for (int i = 0; i < 3; ++i) {
            auto current = consume(true, i == 0);
            begin(image, w, h); end(base);
            finish(current, minus.Get());
        }

        // The list just submitted is the first of eight uninterrupted pairs.
        // Present still needs the private motion and depth for model history.
        for (int i = 0; i < 8; ++i) {
            if (i) { begin(image, w, h); end(base); }
            auto current = take(queue.Get());
            const auto& v = current.vectors;
            require(current.token == token && !current.failed && !current.ambiguous &&
                    !current.scene && !current.applied && !current.delta_source &&
                    v.texture && v.texture != motion && v.motion.texture == v.texture.Get() &&
                    v.depth && v.depth.Get() != image && v.motion.depth == v.depth.Get() &&
                    v.motion.depth_width == w && v.motion.depth_height == h,
                    "Auto overlap fallback must preserve only motion and depth for eight frames");
            finish(current, nullptr);
        }
        begin(image, w, h); end(base);
        finish(consume(true, false), plus.Get());
        begin(image, w, h); end(base + 32);
        auto recovered = consume(true, true);
        require(recovered.depth_test, "Auto recovered without depth rejection");
        finish(recovered, plus.Get());
    }

    void switch_input(ID3D12Resource* image, UINT w, UINT h)
    {
        // Keep the context address and all dimensions unchanged. Neither another game
        // input nor a different backend for the same input may inherit the prior delta.
        for (int route : {NR_XESS, NR_DLSS}) {
            for (int i = 0; i < 4; ++i) {
                begin(image, w, h, false, route, NR_XESS);
                end(i == 3 ? base - 32 : base);
                auto frame = consume(i >= 2, i == 3);
                require(frame.route == route && frame.backend == NR_XESS, "wrong game input or backend");
                finish(frame, i >= 2 ? minus.Get() : nullptr);
            }
        }
        begin(image, w, h); end(base);
        auto seed = consume(true, false);
        require(seed.route == NR_DLSS && seed.backend == NR_FSR, "backend switch changed the DLSS input");
        finish(seed, plus.Get());
        begin(image, w, h); end(base + 32);
        finish(consume(true, true), nullptr);
        std::puts("PASS: Auto DLSS/FSR -> XeSS -> DLSS/XeSS -> DLSS/FSR without stale projections");
    }

    void disable()
    {
        invalidate();
        configure(nullptr, NR_AUTO, NR_POST, false, true, false);
        suspend(1000);
    }

    void resume(int position = NR_POST)
    {
        invalidate();
        configure(queue.Get(), NR_AUTO, position, false, true, false);
    }

    std::weak_ptr<int> seed(int position = NR_POST)
    {
        resume(position);
        for (int i = 0; i < 2; ++i) {
            begin(); end(base);
            finish(consume(false, false), nullptr);
        }
        begin(); end(base);
        auto frame = take(queue.Get());
        require(frame.scene && frame.stage == position && frame.vectors.motion.reset && !frame.delta_source,
                "re-enable published stale history");
        auto alive = Witness::watch(frame.scene.Get());
        finish(frame, plus.Get());
        return alive;
    }

    void toggles()
    {
        disable();
        for (int i = 0; i < 8; ++i) {
            auto scene = seed();
            begin(); end(base + 32);
            finish(consume(true, true), plus.Get());
            drain();
            disable();
            require(!scene.expired(), "quick toggle released warm buffers");
            if (i % 2) {
                suspend(6000); // five seconds off, simulated clock
                require(scene.expired(), "long toggle retained completed buffers");
            }
        }

        // Simulate ReShade's execute event and pause *before* the real execute.
        // A projection still references the previous seed, even after a long pause.
        auto scene = seed();
        begin();
        VoltaEndUpscaleD3D12(token, TRUE);
        barrier(output.Get(), read_state, dst);
        check(list->Close());
        submitted(queue.Get(), list.Get());
        std::thread([this] { disable(); suspend(6000); }).join();
        require(!scene.expired(), "execute callback retired a list before ExecuteCommandLists");
        resume();
        ID3D12CommandList* lists[]{list.Get()};
        queue->ExecuteCommandLists(1, lists);
        discarded(list.Get()); // game is about to reset an already submitted list
        drain();
        disable(); suspend(6000);
        require(scene.expired(), "submitted list was not reclaimed after Reset and retirement");

        // A PRE replacement borrowed by the upscaler must survive a mid-call
        // disable, and the matching End must restore it before a rapid re-enable.
        seed(NR_PRE);
        auto* pre = begin(nullptr, 0, 0, true);
        auto replacement = Witness::watch(pre);
        bool blocked = false;
        std::thread([&] {
            disable(); suspend(6000); resume();
            // A second thread cannot claim the unfinished PRE recording.
            UpscaleFrame probe{};
            probe.list = list.Get();
            ID3D12Resource* unused = nullptr;
            const auto next = VoltaBeginUpscaleD3D12(&probe, &unused);
            blocked = next == UINT64_MAX && !unused;
            VoltaEndUpscaleD3D12(next, FALSE);
        }).join();
        require(blocked, "rapid re-enable let a worker overwrite the open PRE recording");
        require(!replacement.expired(), "PRE replacement freed inside the adapter");
        VoltaEndUpscaleD3D12(token, TRUE);
        barrier(pre, common, src);
        copy(pre, 0, true);
        barrier(pre, src, common);
        barrier(output.Get(), read_state, dst);
        submit(true);
        require(!take(queue.Get()).token, "cancelled PRE packet appeared in the new session");
        void* data = nullptr;
        check(readback->Map(0, nullptr, &data));
        UINT value = *static_cast<UINT*>(data);
        readback->Unmap(0, nullptr);
        require(value == base + 32, "PRE replacement changed during interleaving");
        discarded(list.Get());
        drain();
        disable(); suspend(6000);
        require(replacement.expired(), "completed PRE resources were not reclaimed");

        // Block only the WARP retirement fence. Polling during idle frames must
        // neither block the controller nor release the slot on a CPU timeout.
        scene = seed();
        begin(); end(base + 32);
        ComPtr<ID3D12Fence> gate;
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)));
        check(queue->Wait(gate.Get(), 1));
        finish(consume(true, true), nullptr);
        const auto start = GetTickCount64();
        disable(); suspend(6000);
        const auto elapsed = GetTickCount64() - start;
        const bool retained = !scene.expired();
        check(gate->Signal(1));
        drain();
        require(retained && elapsed < 1000, "suspend waited for or freed a busy slot");
        suspend(6020);
        require(scene.expired(), "completed busy slot retained");
        seed();
        begin(); end(base + 32);
        finish(consume(true, true), nullptr);
        std::printf("PASS: WARP quick and 5s toggles, pre-submit, PRE overlap, busy queue (%llu ms)\n", elapsed);
    }
};
} // namespace

int wmain()
{
    try {
        Test test;
        test.run();
        test.toggles();
        std::puts("PASS: WARP scheduler overlap, seed, delta isolation, recovery, Auto fallback and D32S8 planes");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
