#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <new>
#include "frame_probe.h"

namespace frame_probe {
namespace {
using Microsoft::WRL::ComPtr;
constexpr UINT ui_w = 448, ui_h = 48, tile_w = 64, tile_h = 32;
constexpr UINT ui = ui_w * ui_h, tile = tile_w * tile_h, pixels = ui + tile * 2;
constexpr UINT ring = 6;
// Each row is a multiple of 256 bytes, each footprint starts at a multiple of 512.
struct Slot {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Resource> read;
    UINT64 value = 0, id = 0;
};
struct Phase {
    Slot slots[ring];
    UINT head = 0, count = 0;
    UINT64 history = 0;
    BYTE luma[2][pixels]{};
};
struct State {
    IDXGISwapChain* chain = nullptr;  // identity only, never hold a swap chain or its back buffers
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12Fence> fence;
    UINT64 last = 0;
    UINT width = 0, height = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    bool failed = false;
    Phase phases[2];
};
State* state = nullptr;
SRWLOCK mutex = SRWLOCK_INIT;
struct Unlock { ~Unlock() { ReleaseSRWLockExclusive(&mutex); } };

bool init_slot(ID3D12Device* device, Slot& slot)
{
    if (slot.read) return SUCCEEDED(slot.alloc->Reset()) && SUCCEEDED(slot.list->Reset(slot.alloc.Get(), nullptr));
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = pixels * 4;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&slot.alloc))) &&
        SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, slot.alloc.Get(), nullptr, IID_PPV_ARGS(&slot.list))) &&
        SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                                  nullptr, IID_PPV_ARGS(&slot.read)));
}

bool consume(Phase& p, int phase, bool ten, Sample& out)
{
    Slot& slot = p.slots[p.head];
    D3D12_RANGE range{0, pixels * 4};
    void* data = nullptr;
    if (FAILED(slot.read->Map(0, &range, &data))) return false;
    const auto* src = static_cast<const UINT*>(data);
    BYTE* lag2 = p.luma[p.history & 1];
    const BYTE* lag1 = p.luma[1 - (p.history & 1)];
    out = {};
    out.id = slot.id;
    out.phase = phase;
    auto measure = [&](UINT start, UINT n, double& mean, double& change, double& second) {
        UINT sum = 0, d1 = 0, d2 = 0;
        for (UINT i = start; i < start + n; ++i) {
            const UINT v = src[i];
            const UINT r = ten ? v & 1023 : v & 255;
            const UINT g = ten ? (v >> 10) & 1023 : (v >> 8) & 255;
            const UINT b = ten ? (v >> 20) & 1023 : (v >> 16) & 255;
            const UINT y = ten ? ((67*r + 174*g + 15*b) * 255 + 130944) / 261888
                               : (54*r + 183*g + 19*b + 128) >> 8;
            sum += y;
            d1 += y > lag1[i] ? y - lag1[i] : lag1[i] - y;
            d2 += y > lag2[i] ? y - lag2[i] : lag2[i] - y;
            lag2[i] = static_cast<BYTE>(y);
            if (!start && y >= 120) ++out.ui_bright;
        }
        mean = double(sum) / n;
        if (p.history) change = double(d1) / n;
        if (p.history >= 2) second = double(d2) / n;
    };
    measure(0, ui, out.ui_mean, out.ui_change, out.ui_lag2);
    measure(ui, tile * 2, out.scene_mean, out.scene_change, out.scene_lag2);
    D3D12_RANGE written{0, 0};
    slot.read->Unmap(0, &written);
    ++p.history;
    p.head = (p.head + 1) % ring;
    --p.count;
    return true;
}
} // namespace

bool sample(IDXGISwapChain* chain, ID3D12CommandQueue* queue, uint64_t id, int phase, Sample& previous)
{
    if (!chain || !queue || unsigned(phase) > 1 || !TryAcquireSRWLockExclusive(&mutex)) return false;
    Unlock unlock;
    if (state && (state->failed || state->chain != chain || state->queue.Get() != queue)) return false;
    if (queue->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT) return false;
    ComPtr<IDXGISwapChain3> swap;
    ComPtr<ID3D12Resource> buffer;
    if (FAILED(chain->QueryInterface(IID_PPV_ARGS(&swap))) ||
        FAILED(swap->GetBuffer(swap->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&buffer)))) return false;
    const auto d = buffer->GetDesc();
    const bool ten = d.Format == DXGI_FORMAT_R10G10B10A2_UNORM;
    if ((!ten && d.Format != DXGI_FORMAT_R8G8B8A8_UNORM && d.Format != DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) ||
        d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.Width < ui_w || d.Height < 240 ||
        d.DepthOrArraySize != 1 || d.SampleDesc.Count != 1) return false;
    if (!state) {
        ComPtr<ID3D12Device> device, owner;
        ComPtr<ID3D12Fence> fence;
        // ReShade can return the proxy from resource::GetDevice and the native
        // device from queue::GetDevice. Use the presenting queue for all creation.
        if (FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) || FAILED(buffer->GetDevice(IID_PPV_ARGS(&owner)))) return false;
        const auto a = device->GetAdapterLuid(), b = owner->GetAdapterLuid();
        if (a.LowPart != b.LowPart || a.HighPart != b.HighPart ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;
        state = new(std::nothrow) State;
        if (!state) return false;
        state->chain = chain;
        state->queue = queue;
        state->device = device;
        state->fence = fence;
        state->width = UINT(d.Width);
        state->height = d.Height;
        state->format = d.Format;
    }
    auto& s = *state;
    if (s.width != d.Width || s.height != d.Height || s.format != d.Format) return false;
    auto& p = s.phases[phase];
    const UINT64 done = s.fence->GetCompletedValue();
    if (done == UINT64_MAX) return false;
    const bool ready = p.count && p.slots[p.head].value <= done && consume(p, phase, ten, previous);
    if (p.count == ring) return ready; // skip capture rather than wait
    Slot& slot = p.slots[(p.head + p.count) % ring];
    if (!init_slot(s.device.Get(), slot)) { s.failed = true; return ready; }
    auto* list = slot.list.Get();
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {buffer.Get(), 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE};
    list->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.pResource = buffer.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.pResource = slot.read.Get();
    auto copy = [&](UINT offset, UINT x, UINT y, UINT w, UINT h) {
        dst.PlacedFootprint = {UINT64(offset)*4, {d.Format, w, h, 1, w*4}};
        D3D12_BOX box{x, y, 0, x+w, y+h, 1};
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
    };
    copy(0, 0, 0, ui_w, ui_h);
    copy(ui, s.width / 3, s.height / 3, tile_w, tile_h);
    copy(ui + tile, s.width * 2 / 3, s.height * 2 / 3, tile_w, tile_h);
    b.Transition = {buffer.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT};
    list->ResourceBarrier(1, &b);
    if (FAILED(list->Close())) { s.failed = true; return ready; }
    ID3D12CommandList* lists[]{list};
    queue->ExecuteCommandLists(1, lists);
    slot.id = id;
    slot.value = ++s.last;
    if (FAILED(queue->Signal(s.fence.Get(), slot.value))) s.failed = true;
    ++p.count;
    return ready;
}

void reset()
{
    AcquireSRWLockExclusive(&mutex);
    Unlock unlock;
    if (!state) return;
    auto& s = *state;
    if (s.fence->GetCompletedValue() < s.last) {
        if (s.failed && FAILED(s.queue->Signal(s.fence.Get(), s.last)) && SUCCEEDED(s.device->GetDeviceRemovedReason()))
            return; // a live device may still reference the readbacks
        if (FAILED(s.fence->SetEventOnCompletion(s.last, nullptr)) && SUCCEEDED(s.device->GetDeviceRemovedReason())) return;
    }
    delete state;
    state = nullptr;
}
} // namespace frame_probe
