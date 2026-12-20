#include "motion_feed.h"
#include <cmath>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace {
// The game can discard or reset a list without ever executing it. The token travels with the list
// (including through a ReShade proxy), and only an execution on the presentation queue publishes it.
constexpr GUID kRecording = {0x18aebb27, 0xf934, 0x4b28, {0x8f,0xf6,0x5b,0x37,0x01,0x2c,0x5d,0x6a}};
constexpr GUID kSnapshot = {0xc336cc7e, 0x7bac, 0x47bb, {0xa1,0xf4,0xba,0x35,0x55,0x38,0xca,0x85}};
struct Feed {
    std::mutex lock;
    std::atomic<ID3D12CommandQueue*> queue{nullptr};  // identity only
    std::atomic<UINT64> pending{0};
    UINT64 serial = 0;
    bool seen = false;
    MotionSnapshot recording, ready;
};
// No D3D releases from a DLL static destructor. The session calls listen(nullptr) on detach.
Feed& feed = *new Feed;

void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resource, 0, from, to};
    list->ResourceBarrier(1, &barrier);
}

// A copy is needed at dispatch time: games may recycle this surface before Present. Bind its lifetime
// to the input resource, so even an unsubmitted or discarded recording cannot leave a dangling GPU copy.
ComPtr<ID3D12Resource> snapshot_for(ID3D12Resource* source, D3D12_RESOURCE_DESC desc)
{
    static std::mutex snapshots;
    std::lock_guard guard(snapshots);
    ComPtr<ID3D12Resource> texture;
    UINT bytes = sizeof(ID3D12Resource*);
    if (SUCCEEDED(source->GetPrivateData(kSnapshot, &bytes, texture.GetAddressOf()))) return texture;
    ComPtr<ID3D12Device> device;
    if (FAILED(source->GetDevice(IID_PPV_ARGS(&device)))) return {};
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    desc.Alignment = 0;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.MipLevels = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    // Snapshot a typeless depth SRV into a compatible, unambiguous single-channel float resource.
    if (desc.Format == DXGI_FORMAT_R32_TYPELESS) desc.Format = DXGI_FORMAT_R32_FLOAT;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                nullptr, IID_PPV_ARGS(&texture))) ||
        FAILED(source->SetPrivateDataInterface(kSnapshot, texture.Get()))) return {};
    return texture;
}

bool fits(const D3D12_RESOURCE_DESC& desc, UINT width, UINT height)
{
    return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.DepthOrArraySize == 1 && desc.SampleDesc.Count == 1 &&
           width && height && width <= desc.Width && height <= desc.Height;
}

void record_copy(ID3D12GraphicsCommandList* list, ID3D12Resource* source, ID3D12Resource* texture,
                 D3D12_RESOURCE_STATES before, const D3D12_BOX* box)
{
    const bool barrier = !(before & D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (barrier) transition(list, source, before, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(list, texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
    src.Type = dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.pResource = source;
    dst.pResource = texture;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, box);
    transition(list, texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    if (barrier) transition(list, source, D3D12_RESOURCE_STATE_COPY_SOURCE, before);
}

void finish_recording(ID3D12CommandQueue* queue, ID3D12CommandList* list)
{
    if (!list || !feed.pending.load(std::memory_order_acquire)) return;
    UINT64 token = 0;
    UINT bytes = sizeof(token);
    if (FAILED(list->GetPrivateData(kRecording, &bytes, &token)) || !token) return;
    std::lock_guard guard(feed.lock);
    if (token != feed.pending) return;
    if (queue && queue == feed.queue) feed.ready = std::move(feed.recording);
    feed.recording = {};
    feed.pending = 0;
}
}  // namespace

void motion_feed::listen(ID3D12CommandQueue* queue)
{
    if (feed.queue == queue) return;
    std::lock_guard guard(feed.lock);
    feed.queue = queue;
    ++feed.serial;
    feed.seen = false;
    feed.recording = {};
    feed.ready = {};
    feed.pending = 0;
}

void motion_feed::submitted(ID3D12CommandQueue* queue, ID3D12CommandList* list) { finish_recording(queue, list); }
void motion_feed::discarded(ID3D12CommandList* list) { finish_recording(nullptr, list); }

MotionSnapshot motion_feed::take(ID3D12CommandQueue* queue)
{
    if (!queue || feed.queue != queue) return {};
    std::lock_guard guard(feed.lock);
    MotionSnapshot frame = std::move(feed.ready);
    feed.ready = {};
    ++feed.serial;
    feed.seen = false;
    // Never use a recording first submitted after the frame boundary as this frame's motion.
    feed.pending = 0;
    feed.recording = {};
    return frame;
}

// The optional FFX provider calls this while both inputs are valid compute SRVs. A single token
// carries both snapshots, so a discarded list cannot pair stale depth with fresh motion.
extern "C" __declspec(dllexport) void WINAPI VoltaSubmitMotionDepthD3D12(
    ID3D12GraphicsCommandList* list, ID3D12Resource* source, UINT state, UINT width, UINT height,
    float scale_x, float scale_y, float bias_x, float bias_y, BOOL reset,
    ID3D12Resource* depth, UINT depth_width, UINT depth_height, float depth_bias, BOOL depth_inverted)
{
    if (!feed.queue || !list || !source || list->GetType() != D3D12_COMMAND_LIST_TYPE_DIRECT) return;
    UINT64 token;
    {
        std::lock_guard guard(feed.lock);
        if (!feed.queue) return;
        token = ++feed.serial;
        // Multiple viewports or overlapping recordings cannot safely share a single history. Invalidate
        // even a previously submitted snapshot and wait for a frame with exactly one dispatch.
        if (feed.seen) {
            feed.ready = {};
            feed.recording = {};
            feed.pending = 0;
            return;
        }
        feed.seen = true;
    }
    const auto desc = source->GetDesc();
    if (!fits(desc, width, height) ||
        (desc.Format != DXGI_FORMAT_R16G16_FLOAT && desc.Format != DXGI_FORMAT_R32G32_FLOAT) ||
        !std::isfinite(scale_x) || !std::isfinite(scale_y) ||
        !std::isfinite(bias_x) || !std::isfinite(bias_y)) return;
    MotionSnapshot snapshot;
    snapshot.texture = snapshot_for(source, desc);
    if (!snapshot.texture) return;
    const auto before = static_cast<D3D12_RESOURCE_STATES>(state);
    const D3D12_BOX box{0, 0, 0, width, height, 1};
    record_copy(list, source, snapshot.texture.Get(), before, &box);
    snapshot.motion = {snapshot.texture.Get(), D3D12_RESOURCE_STATE_COMMON, 0, 0, width, height,
                       scale_x, scale_y, bias_x, bias_y, reset != FALSE};

    if (depth && depth != source && before == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE &&
        std::isfinite(depth_bias) && depth_bias >= 0.0f) {
        const auto dd = depth->GetDesc();
        if (fits(dd, depth_width, depth_height) && (dd.Format == DXGI_FORMAT_R32_FLOAT || dd.Format == DXGI_FORMAT_R32_TYPELESS)) {
            snapshot.depth = snapshot_for(depth, dd);
            if (snapshot.depth) {
                // Depth-stencil copies require the whole subresource and a null box. Keep any padding
                // in this copy and crop the plain R32_FLOAT snapshot during the bridge's buffer copy.
                const D3D12_BOX region{0, 0, 0, depth_width, depth_height, 1};
                record_copy(list, depth, snapshot.depth.Get(), before,
                            (dd.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ? nullptr : &region);
                snapshot.motion.depth = snapshot.depth.Get();
                snapshot.motion.depth_width = depth_width;
                snapshot.motion.depth_height = depth_height;
                snapshot.motion.depth_bias = depth_bias;
                snapshot.motion.depth_inverted = depth_inverted != FALSE;
            }
        }
    }

    std::lock_guard guard(feed.lock);
    if (!feed.queue || token != feed.serial) return;
    if (FAILED(list->SetPrivateData(kRecording, sizeof(token), &token))) return;
    feed.recording = std::move(snapshot);
    feed.pending.store(token, std::memory_order_release);
}

// Keep accepting motion from providers built before depth support.
extern "C" __declspec(dllexport) void WINAPI VoltaSubmitMotionD3D12(
    ID3D12GraphicsCommandList* list, ID3D12Resource* source, UINT state, UINT width, UINT height,
    float scale_x, float scale_y, float bias_x, float bias_y, BOOL reset)
{
    VoltaSubmitMotionDepthD3D12(list, source, state, width, height, scale_x, scale_y, bias_x, bias_y, reset,
                               nullptr, 0, 0, 0.0f, FALSE);
}
