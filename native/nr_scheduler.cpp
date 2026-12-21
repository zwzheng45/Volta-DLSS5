#include "nr_scheduler.h"
#include "scene_apply.h"
#include "gpu_resource_trace.h"
#include <cmath>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace {
constexpr GUID kToken = {0xdb79bd8c,0xf728,0x4793,{0xb7,0x4c,0x43,0xf1,0xcb,0xc9,0xa7,0x4a}};
struct Slot {
    SceneApply apply;
#ifdef VOLTA_FRAME_TRACE
    UINT64 measured = 0;
#endif
    ComPtr<ID3D12Resource> scene, result, motion, depth, depth_plane;
    ComPtr<ID3D12Fence> retired;
    ID3D12Device* owner = nullptr; // identified while the slot's fence retains this device
    UINT64 until = 0;
    // A list spanning Present still references its scratch buffers. Quarantine that
    // recording until Reset/destroy. The execute callback precedes submission.
    UINT64 late = 0;
    bool holds_previous = false;
    ComPtr<ID3D12CommandQueue> late_queue;
    bool available() const { return !late && (!until || (retired && retired->GetCompletedValue() >= until)); }
    void signal(ID3D12CommandQueue* queue, UINT64 value) {
        until = FAILED(queue->Signal(retired.Get(), value)) ? UINT64_MAX : value;
    }
};
struct SceneKey {
    uintptr_t context;
    int route, backend, stage;
    UINT width, height, out_width, out_height;
    UINT x, y, mx, my;
    DXGI_FORMAT format;
    UINT mw, mh;
    bool operator==(const SceneKey&) const = default;
};
struct Key {
    SceneKey scene;
    UINT dw, dh;
    float depth_bias;
    bool inverted;
    bool continues(const Key& prior) const {
        // Depth is optional for reprojection. Its layout matters only if both
        // frames supply a map that the shader will actually compare.
        return scene == prior.scene && (!dw || !prior.dw ||
            (dw == prior.dw && dh == prior.dh && depth_bias == prior.depth_bias && inverted == prior.inverted));
    }
};
struct State {
    std::mutex mutex;
    ID3D12CommandQueue* queue = nullptr;
    int route = NR_AUTO, position = NR_AUTOPOS;
    bool split = false, history = true, packed_hdr = false;
    UINT64 counter = 0;
    std::atomic<UINT64> pending{0};
    std::atomic<unsigned> late_count{0};
    Slot slots[4];
    unsigned next = 0;
    Slot* slot = nullptr;
    // NrSession serializes take/finish, while the game may already be recording
    // the next frame on a worker. Pin this slot through the bridge's last copy.
    struct Presenting {
        Slot* slot = nullptr;
        ComPtr<ID3D12CommandQueue> queue;
        UINT64 token = 0;
        Key key{};
    } presenting;
    UpscaleFrame call{};
    ScheduledFrame packet{};
    bool submitted = false, seen = false, replaced = false, discarded = false, recording = false;
    bool cancelled = false;
    ULONGLONG suspended_at = 0;
    // Observe the queue without touching any game textures until a stream has
    // actually submitted in order. Generated frames and unrelated queues break it.
    unsigned consecutive = 0;
    // A stream can submit on the correct queue but record the following
    // scene before the current delta is available. Let Present take over
    // until the producer repeatedly leaves a usable publication window.
    unsigned missed_publications = 0, settle = 0;
    static constexpr unsigned stable_pairs = 8;
    bool dlss_provider = false;
    int confirmed_route = NR_AUTO;
    uintptr_t confirmed_context = 0;
    ComPtr<ID3D12CommandQueue> used_queue;
    // Always publish and retire these as one frame. The bridge never writes back
    // to the captured scene when exporting a delta.
    ComPtr<ID3D12Resource> last_delta, last_depth, last_scene;
    float last_exposure = 1;
    UINT64 last_token = 0;
    bool last_applied = false;
    Key key{}, previous{};
    void reset_history() {
        last_delta.Reset(); last_depth.Reset(); last_scene.Reset();
        last_token = 0;
        last_applied = false;
        previous = {};
    }
    void settings_changed() {
        reset_history();
        missed_publications = settle = 0;
        // Begin and End can straddle an overlay edit on another thread. Never
        // record the new stage over textures already referenced by this list.
        // Keep the slot pinned and restore any pre-upscale substitution in End.
        if (slot) packet.failed = true;
    }
};
// Like the legacy motion feed, release device objects explicitly, never under the loader lock.
State& s = *new State;
std::atomic<int> ffx_generation{-1};
thread_local UINT64 outer = 0;
constexpr UINT64 nested = ~UINT64(0);
constexpr auto common = D3D12_RESOURCE_STATE_COMMON;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
bool shader_read(D3D12_RESOURCE_STATES state)
{
    return state == kRead || state == D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE ||
           state == D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
}

void barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    if (from == to) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {texture, 0, from, to};
    list->ResourceBarrier(1, &b);
}

bool fits(const D3D12_RESOURCE_DESC& d, UINT x, UINT y, UINT w, UINT h)
{
    return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1 && d.SampleDesc.Count == 1 &&
           w && h && x <= d.Width && y <= d.Height && w <= d.Width - x && h <= d.Height - y;
}

bool make_texture(ComPtr<ID3D12Resource>& tex, DXGI_FORMAT fmt, UINT w, UINT h, const char* name)
{
    if (tex) {
        const auto d = tex->GetDesc();
        if (d.Width == w && d.Height == h && d.Format == fmt) return true;
    }
    ComPtr<ID3D12Device> device;
    if (FAILED(s.call.list->GetDevice(IID_PPV_ARGS(&device)))) return false;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h;
    d.Format = fmt;
    d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    tex.Reset();
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, common, nullptr, IID_PPV_ARGS(&tex)))) return false;
    gpu_resource_trace::tag(tex.Get(), name);
    return true;
}

void copy(ID3D12Resource* dst, D3D12_RESOURCE_STATES ds, ID3D12Resource* src, D3D12_RESOURCE_STATES ss,
          UINT w, UINT h, UINT x = 0, UINT y = 0, bool whole = false, UINT ox = 0, UINT oy = 0)
{
    auto* list = s.call.list;
    D3D12_TEXTURE_COPY_LOCATION a{}, b{};
    a.pResource = dst; b.pResource = src;
    a.Type = b.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    const D3D12_BOX box{x, y, 0, x+w, y+h, 1};
    barrier(list, src, ss, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(list, dst, ds, D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyTextureRegion(&a, ox, oy, 0, &b, whole ? nullptr : &box);
    barrier(list, dst, D3D12_RESOURCE_STATE_COPY_DEST, ds);
    barrier(list, src, D3D12_RESOURCE_STATE_COPY_SOURCE, ss);
}

// D32S8 and R32_FLOAT are different copy families. Copy all of plane 0 to
// slot-owned scratch first. Keep the device's pitch (it may differ from R32's)
// and crop only when reading the buffer back as an ordinary float texture.
bool copy_depth_plane(Slot& slot, const BridgeMotion& m, const D3D12_RESOURCE_DESC& dd)
{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT rows = 0;
    UINT64 bytes = 0, total = 0;
    slot.owner->GetCopyableFootprints(&dd, 0, 1, 0, &fp, &rows, &bytes, &total);
    const auto& plane = fp.Footprint;
    if (total == UINT64_MAX || fp.Offset || rows != dd.Height || bytes != dd.Width * sizeof(float) ||
        plane.Width != dd.Width || plane.Height != dd.Height || plane.Depth != 1 || plane.RowPitch < bytes ||
        (plane.Format != DXGI_FORMAT_R32_TYPELESS && plane.Format != DXGI_FORMAT_R32_FLOAT)) return false;
    const UINT64 size = UINT64(plane.RowPitch) * rows;
    if (!slot.depth_plane || slot.depth_plane->GetDesc().Width < size) {
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = size;
        d.Height = d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        slot.depth_plane.Reset();
        if (FAILED(slot.owner->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, common,
                                                       nullptr, IID_PPV_ARGS(&slot.depth_plane)))) return false;
        gpu_resource_trace::tag(slot.depth_plane.Get(), "Scene.depthPlane");
    }
    if (!make_texture(slot.depth, DXGI_FORMAT_R32_FLOAT, m.depth_width, m.depth_height, "Scene.depth")) return false;

    auto* list = s.call.list;
    D3D12_TEXTURE_COPY_LOCATION src{}, buf{}, dst{};
    src.Type = dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.pResource = m.depth;
    dst.pResource = slot.depth.Get();
    buf.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    buf.pResource = slot.depth_plane.Get();
    buf.PlacedFootprint = fp;
    // Only subresource zero changes state. The stencil plane is never touched.
    barrier(list, src.pResource, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(list, buf.pResource, common, D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyTextureRegion(&buf, 0, 0, 0, &src, nullptr);
    barrier(list, src.pResource, D3D12_RESOURCE_STATE_COPY_SOURCE, kRead);
    barrier(list, buf.pResource, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(list, dst.pResource, common, D3D12_RESOURCE_STATE_COPY_DEST);
    buf.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32_FLOAT;
    const D3D12_BOX box{0, 0, 0, m.depth_width, m.depth_height, 1};
    list->CopyTextureRegion(&dst, 0, 0, 0, &buf, &box);
    barrier(list, dst.pResource, D3D12_RESOURCE_STATE_COPY_DEST, common);
    barrier(list, buf.pResource, D3D12_RESOURCE_STATE_COPY_SOURCE, common);
    return true;
}

void depth(Slot& slot, const BridgeMotion& m)
{
    auto& out = s.packet.vectors;
    if (!out.texture || out.depth || !m.depth || !std::isfinite(m.depth_bias) || m.depth_bias < 0) return;
    const auto dd = m.depth->GetDesc();
    if (!fits(dd, 0, 0, m.depth_width, m.depth_height) || (dd.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) return;
    if (dd.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT || dd.Format == DXGI_FORMAT_R32G8X24_TYPELESS) {
        if (!copy_depth_plane(slot, m, dd)) return;
    } else {
        if (dd.Format != DXGI_FORMAT_R32_FLOAT && dd.Format != DXGI_FORMAT_R32_TYPELESS) return;
        const bool whole = (dd.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
        if (!make_texture(slot.depth, DXGI_FORMAT_R32_FLOAT, whole ? UINT(dd.Width) : m.depth_width,
                          whole ? dd.Height : m.depth_height, "Scene.depth")) return;
        copy(slot.depth.Get(), common, m.depth, kRead, m.depth_width, m.depth_height, 0, 0, whole);
    }
    out.depth = slot.depth;
    out.motion.depth = slot.depth.Get();
    out.motion.depth_width = m.depth_width; out.motion.depth_height = m.depth_height;
    out.motion.depth_bias = m.depth_bias; out.motion.depth_inverted = m.depth_inverted;
}

void vectors(Slot& slot)
{
    const auto& m = s.call.motion;
    if (!m.texture || !shader_read(m.state) || !std::isfinite(m.scale_x) || !std::isfinite(m.scale_y) ||
        !std::isfinite(m.bias_x) || !std::isfinite(m.bias_y) || !m.scale_x || !m.scale_y) return;
    const auto md = m.texture->GetDesc();
    if (!fits(md, m.x, m.y, m.width, m.height) ||
        (md.Format != DXGI_FORMAT_R16G16_FLOAT && md.Format != DXGI_FORMAT_R32G32_FLOAT) ||
        !make_texture(slot.motion, md.Format, m.width, m.height, "Scene.motion")) return;
    copy(slot.motion.Get(), common, m.texture, m.state, m.width, m.height, m.x, m.y);
    auto& out = s.packet.vectors;
    out.texture = slot.motion;
    out.motion = {slot.motion.Get(), common, 0, 0, m.width, m.height, m.scale_x, m.scale_y, m.bias_x, m.bias_y, m.reset};
    depth(slot, m);
}

// Copy the unmodified scene for CUDA. Only the previous, already ordered delta may be read
// by this list. Do not call the queue-level CUDA bridge while the game is still recording.
void stage(Slot& slot, int position)
{
    const auto& f = s.call;
    const bool pre = position == NR_PRE;
    auto* src = pre ? f.color : f.output;
    auto& m = s.packet.vectors.motion;
    // Decide before recording any write to the game. Present can still use
    // motion for model history, independently of scene reprojection.
    if (s.position == NR_AUTOPOS && (s.settle || (m.reset && !s.last_applied) ||
                                    (!s.packet.vectors.depth && !s.last_delta))) return;
    if (!src || !m.texture || (pre && !shader_read(f.color_state)) ||
        (!pre && f.output_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS && !shader_read(f.output_state))) return;
    const auto d = src->GetDesc();
    const UINT w = pre ? f.width : f.out_width, h = pre ? f.height : f.out_height;
    const UINT x = pre ? f.color_x : f.output_x, y = pre ? f.color_y : f.output_y;
    const bool linear = d.Format == DXGI_FORMAT_R16G16B16A16_FLOAT ||
                        (s.packed_hdr && d.Format == DXGI_FORMAT_R11G11B10_FLOAT);
    if (!fits(d, x, y, w, h) || (pre && (x || y || w != d.Width || h != d.Height)) ||
        (d.Format != DXGI_FORMAT_R8G8B8A8_UNORM && d.Format != DXGI_FORMAT_B8G8R8A8_UNORM &&
         d.Format != DXGI_FORMAT_R10G10B10A2_UNORM && !linear) || linear != bool(f.hdr) ||
        (linear && (!std::isfinite(f.pre_exposure) || f.pre_exposure <= 0 || f.pre_exposure > 65504))) return;
    if (!make_texture(slot.scene, d.Format, w, h, "Scene.original") ||
        !make_texture(slot.result, d.Format, w, h, "Scene.result")) return;
    s.key = {{f.context, f.route, s.packet.backend, position, f.width, f.height, f.out_width, f.out_height,
              x, y, f.motion.x, f.motion.y, d.Format, m.width, m.height},
             m.depth_width, m.depth_height, m.depth_bias, m.depth_inverted};
    const bool continuing = s.last_delta && s.last_scene && s.last_token + 1 == s.packet.token &&
                            s.key.continues(s.previous);
    // Auto may enter a new scene only with depth. Once the stream is live,
    // a missing map just disables occlusion checks for the affected pairs.
    // A single producer reset on a live scene seeds fresh history in place
    // even if depth also vanished. Repeated resets cannot consume a delta.
    if (s.position == NR_AUTOPOS && !continuing && (m.reset || !s.packet.vectors.depth)) return;
    m.reset = m.reset || !continuing;
    copy(slot.scene.Get(), common, src, pre ? f.color_state : f.output_state, w, h, x, y);
    s.packet.scene = slot.scene;
    s.packet.linear = linear;
    s.packet.exposure = linear ? f.pre_exposure : 1;
    s.packet.stage = position;
    if (m.reset) return;
    if (!slot.apply.record(f.list, slot.scene.Get(), slot.result.Get(), s.last_delta.Get(), m,
                           s.last_depth.Get(), s.packet.exposure, s.split, s.last_scene.Get(), s.last_exposure)) {
        s.packet.failed = true;
        s.packet.scene.Reset();
        return;
    }
    if (pre) {
        barrier(f.list, slot.result.Get(), common, f.color_state);
        s.replaced = true;
    } else {
        copy(src, f.output_state, slot.result.Get(), common, w, h, 0, 0, false, x, y);
    }
    s.packet.applied = true;
    s.packet.delta_source = s.last_token;
    // A nested backend can supply depth later, after the pre-upscale draw.
    s.packet.depth_test = m.depth && s.last_depth;
}

void clear_packet()
{
    s.pending = 0;
    s.packet = {};
    s.call = {};
    s.slot = nullptr;
    s.seen = s.submitted = s.replaced = s.discarded = s.recording = s.cancelled = false;
    s.used_queue.Reset();
}

void retire()
{
    if (!s.slot) return;
    // No Present ordering for a cancelled or late packet. ReShade's execute
    // event runs BEFORE the real queue submission. Reset/destroy on a submitted
    // list proves ExecuteCommandLists returned; only then can a fence follow it.
    if (s.used_queue && !s.pending) s.slot->signal(s.used_queue.Get(), s.packet.token);
    else if (!s.discarded) {
        s.slot->late = s.packet.token;
        s.slot->late_queue = s.used_queue;
        s.slot->holds_previous = s.packet.delta_source != 0;
        ++s.late_count;
    }
}

void release_presenting()
{
    auto& current = s.presenting;
    if (current.slot) current.slot->signal(current.queue.Get(), current.token);
    current = {};
}
} // namespace

extern "C" __declspec(dllexport) void WINAPI VoltaFrameGenerationD3D12(BOOL enabled)
{
    // Diagnostic information only. Never infer a cross-queue dependency from this.
    ffx_generation.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

extern "C" __declspec(dllexport) UINT64 WINAPI VoltaBeginUpscaleD3D12(const UpscaleFrame* input, ID3D12Resource** color)
{
    if (!input || !color || input->bytes != sizeof(UpscaleFrame) || !input->list) return 0;
    *color = nullptr;
    std::lock_guard guard(s.mutex);
    if (outer) {
        if (s.packet.token == outer && s.call.route == NR_DLSS && input->list == s.call.list &&
            input->width == s.call.width && input->height == s.call.height) {
            if (input->backend != NR_AUTO) s.packet.backend = input->backend;
            // NGX exposes no depth state. A nested backend can supply it for history
            // and post-upscale projection, never retroactively for the pre pass.
            if (s.slot && !s.packet.failed) depth(*s.slot, input->motion);
        }
        return nested;
    }
    if (!s.queue || s.route == NR_PRESENT || input->list->GetType() != D3D12_COMMAND_LIST_TYPE_DIRECT) return nested;
    if (s.seen) { s.packet.ambiguous = true; return nested; }
    s.seen = true;
    s.call = *input;
    // The DLSS-only OptiScaler profile has one possible input. Only its
    // backend-only providers have an unspecified route. A real outer NGX call
    // or an independent native FSR/XeSS call always keeps its own identity.
    if (s.dlss_provider && input->route == NR_AUTO &&
        (input->backend == NR_FSR || input->backend == NR_XESS || input->backend == NR_NATIVE)) {
        s.call.route = NR_DLSS;
        s.packet.bound_input = true;
    }
    s.packet.route = s.call.route;
    s.packet.backend = input->backend;
    s.packet.token = ++s.counter;
#ifdef VOLTA_FRAME_TRACE
    if (s.presenting.token) s.packet.dispatch_flags |= 131072u;
#endif
    s.packet.render_w = input->width;
    s.packet.render_h = input->height;
    s.packet.output_w = input->out_width;
    s.packet.output_h = input->out_height;
    if (input->motion.texture) {
        s.packet.motion_width = input->motion.width;
        s.packet.motion_height = input->motion.height;
    }
    auto* source = s.position == NR_PRE ? input->color : input->output;
    if (source && s.position >= NR_PRE)
        s.packet.scene_format = source->GetDesc().Format;
#ifdef VOLTA_FRAME_TRACE
    if (input->motion.texture) s.packet.motion_format = input->motion.texture->GetDesc().Format;
    if (input->color) {
        const auto d = input->color->GetDesc();
        s.packet.color_format = d.Format;
        s.packet.texture_w = UINT(d.Width);
        s.packet.texture_h = d.Height;
    }
    if (input->motion.depth) s.packet.depth_format = input->motion.depth->GetDesc().Format;
    if (input->output) s.packet.output_format = input->output->GetDesc().Format;
#endif
    if (FAILED(input->list->SetPrivateData(kToken, sizeof(s.counter), &s.counter))) return nested;
#ifdef VOLTA_FRAME_TRACE
    s.packet.dispatch_flags |= 16384u;
#endif
    outer = s.counter;
    s.recording = true;
    if ((s.route != NR_AUTO && s.route != s.call.route) || (!s.history && s.position < NR_PRE)) return outer;
    if (s.consecutive < 2 || s.call.route != s.confirmed_route || input->context != s.confirmed_context) return outer;
    // An unsubmitted projection references *both* slots and the bridge's single
    // delta surface. Retaining COM objects alone cannot stop content overwrite.
    for (auto& slot : s.slots) {
        if (!slot.holds_previous) continue;
        if (!slot.available()) return outer;
        slot.holds_previous = false;
    }
    ComPtr<ID3D12Device> device;
    if (FAILED(input->list->GetDevice(IID_PPV_ARGS(&device)))) return outer;
    ComPtr<ID3D12Device> presenter;
    if (FAILED(s.queue->GetDevice(IID_PPV_ARGS(&presenter)))) return outer;
    const LUID a = device->GetAdapterLuid(), b = presenter->GetAdapterLuid();
    if (a.HighPart != b.HighPart || a.LowPart != b.LowPart) {
        s.packet.failed = true;
        return outer;
    }
    for (unsigned i = 0; i < 4; ++i) {
        Slot& slot = s.slots[s.next++ % 4];
        if (&slot == s.presenting.slot || !slot.available() || (slot.depth && slot.depth == s.last_depth) ||
            (slot.scene && slot.scene == s.last_scene)) continue;
        if (slot.owner && slot.owner != device.Get()) slot = Slot{};
        if (!slot.retired && FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&slot.retired)))) break;
        slot.owner = device.Get();
#ifdef VOLTA_FRAME_TRACE
        // Only read a submitted measurement, after the slot has retired. No GPU wait.
        if (slot.measured) {
            s.packet.metrics = slot.apply.metrics(s.queue, slot.measured);
            slot.measured = 0;
        }
#endif
        s.slot = &slot;
        vectors(slot);
        if (s.position == NR_PRE) stage(slot, NR_PRE);
        if (s.replaced) *color = slot.result.Get();
        break;
    }
    return outer;
}

extern "C" __declspec(dllexport) void WINAPI VoltaEndUpscaleD3D12(UINT64 token, BOOL success)
{
    if (token == nested || !token || outer != token) return;
    outer = 0;
    std::lock_guard guard(s.mutex);
    if (s.packet.token != token) return;
    s.recording = false;
#ifdef VOLTA_FRAME_TRACE
    s.packet.dispatch_flags |= success ? 32768u : 65536u;
#endif
    if (s.replaced) barrier(s.call.list, s.slot->result.Get(), s.call.color_state, common);
    if (s.cancelled) {
        retire();
        clear_packet();
        return;
    }
    if (!success) s.packet.failed = true;
    else if (s.slot && !s.packet.failed && (s.position == NR_POST || s.position == NR_AUTOPOS)) stage(*s.slot, NR_POST);
    s.pending = token;
}

namespace NrScheduler {
void bind_dlss_provider(bool enabled)
{
    std::lock_guard guard(s.mutex);
    s.dlss_provider = enabled;
}

const char* name(int route)
{
    switch (route) {
    case NR_DLSS: return "DLSS";
    case NR_FSR: return "FSR";
    case NR_XESS: return "XeSS";
    case NR_PRESENT: return "Present";
    case NR_NATIVE: return "Native 1:1";
    default: return "Unknown";
    }
}

void configure(ID3D12CommandQueue* queue, int route, int position, bool split, bool history, bool packed_hdr)
{
    std::lock_guard guard(s.mutex);
    if (s.queue != queue || s.route != route) s.consecutive = 0;
    if (s.queue != queue || s.route != route || s.position != position || s.split != split || s.history != history ||
        s.packed_hdr != packed_hdr)
        s.settings_changed();
    s.queue = queue;
    if (queue) s.suspended_at = 0;
    s.route = route;
    s.position = position;
    s.split = split;
    s.history = history;
    s.packed_hdr = packed_hdr;
}

void invalidate()
{
    std::lock_guard guard(s.mutex);
    s.settings_changed();
}

void submitted(ID3D12CommandQueue* queue, ID3D12CommandList* list)
{
    if (!list || (!s.pending.load() && !s.late_count.load())) return;
    UINT64 token = 0;
    UINT bytes = sizeof(token);
    if (FAILED(list->GetPrivateData(kToken, &bytes, &token)) || !token) return;
    std::lock_guard guard(s.mutex);
    if (s.pending != token) {
        for (auto& slot : s.slots) if (slot.late == token) slot.late_queue = queue;
        return;
    }
    if (s.submitted) s.packet.ambiguous = true;
    s.submitted = queue != nullptr;
    s.used_queue = queue;
    if (queue != s.queue) s.packet.failed = true;
}

void discarded(ID3D12CommandList* list)
{
    if (!list || (!s.pending.load() && !s.late_count.load())) return;
    UINT64 token = 0;
    UINT bytes = sizeof(token);
    if (FAILED(list->GetPrivateData(kToken, &bytes, &token)) || !token) return;
    std::lock_guard guard(s.mutex);
    if (s.pending == token) {
        if (!s.submitted) s.discarded = s.packet.failed = true;
        s.pending = 0;
    }
    for (auto& slot : s.slots) if (slot.late == token) {
        if (slot.late_queue) slot.signal(slot.late_queue.Get(), token);
        slot.late_queue.Reset();
        slot.late = 0;
        --s.late_count;
    }
}

ScheduledFrame take(ID3D12CommandQueue* queue)
{
    std::lock_guard guard(s.mutex);
    // A worker is still inside the adapter. Leave the recording intact for
    // EndUpscale, including any pending transition of a replaced input.
    if (s.recording) {
        s.consecutive = 0;
        s.reset_history();
        return {};
    }
#ifdef VOLTA_FRAME_TRACE
    if (s.packet.token) {
        s.packet.submit_queue = reinterpret_cast<uintptr_t>(s.used_queue.Get());
        s.packet.dispatch_flags |= (s.submitted ? 1u : 0u) | (s.used_queue && s.used_queue.Get() != s.queue ? 2u : 0u)
            | (s.discarded ? 4u : 0u) | (s.queue != queue ? 8u : 0u) | (s.packet.failed ? 16u : 0u)
            | (s.packet.ambiguous ? 32u : 0u) | (s.pending ? 64u : 0u) | (s.slot ? 128u : 0u)
            | (s.packet.vectors.texture ? 256u : 0u) | (s.packet.scene ? 512u : 0u)
            | (s.packet.vectors.depth ? 1024u : 0u) | (s.call.motion.reset ? 2048u : 0u)
            | (s.call.hdr ? 4096u : 0u) | (s.packet.applied ? 8192u : 0u);
    }
#endif
    if (s.packet.token && (!s.submitted || s.queue != queue)) s.packet.failed = true;
    if (!s.submitted || s.queue != queue || s.packet.failed || s.packet.ambiguous) {
        s.consecutive = 0;
        s.packet.vectors = {};
        s.packet.scene.Reset();
        if (!s.submitted) s.packet.applied = false;
        s.reset_history();
    } else {
        if (s.confirmed_route != s.packet.route || s.confirmed_context != s.call.context) s.consecutive = 0;
        s.confirmed_route = s.packet.route;
        s.confirmed_context = s.call.context;
        if (s.consecutive < 2) ++s.consecutive;
    }
    s.packet.frame_generation = ffx_generation.load(std::memory_order_relaxed);
    // Once Present has taken this recording it cannot compete with the next
    // BeginUpscale. A late, unsubmitted list must be quarantined immediately.
    if (s.used_queue && s.slot && !s.packet.failed && !s.packet.ambiguous) {
#ifdef VOLTA_FRAME_TRACE
        if (s.packet.applied && !s.packet.failed && !s.packet.ambiguous)
            s.slot->measured = s.packet.token;
#endif
        s.presenting = {s.slot, s.used_queue, s.packet.token, s.key};
        s.slot = nullptr;
    }
    retire();
    auto frame = std::move(s.packet);
    clear_packet();
    // Until finish publishes the new delta, the old one is two frames behind.
    // A worker arriving early can capture the next scene but cannot apply it.
    s.reset_history();
    return frame;
}

void finish(const ScheduledFrame& frame, ID3D12Resource* delta)
{
    std::lock_guard guard(s.mutex);
    if (!s.presenting.token || frame.token != s.presenting.token) return;
    if (s.position == NR_AUTOPOS) {
        if (s.settle) {
            if (s.seen || frame.failed || frame.ambiguous || !frame.vectors.depth)
                s.settle = State::stable_pairs;
            else
                --s.settle;
        } else if (delta && frame.scene && !frame.failed && !frame.ambiguous && s.seen) {
            if (++s.missed_publications >= 2) {
                s.settle = State::stable_pairs;
                s.missed_publications = 0;
            }
        } else {
            s.missed_publications = 0;
        }
    }
    if (delta && frame.scene && !frame.failed && !frame.ambiguous && !s.seen) {
        s.last_delta = delta;
        s.last_depth = frame.vectors.depth;
        s.last_scene = frame.scene;
        s.last_exposure = frame.exposure;
        s.last_token = frame.token;
        s.last_applied = frame.applied;
        s.previous = s.presenting.key;
    }
    release_presenting();
}

static void stop_capture(bool detach, ULONGLONG now)
{
    Slot released[4]; // drop the potentially large buffers outside the lock
    std::unique_lock guard(s.mutex);
    s.consecutive = 0;
    s.queue = nullptr;
    s.settings_changed();
    release_presenting();
    if (s.recording) {
        // A PRE replacement must be transitioned back by the matching End.
        // Keep the borrowed list and slot intact across even a rapid re-enable.
        s.cancelled = true;
    } else {
        retire();
        clear_packet();
    }
    if (!s.suspended_at) {
        s.suspended_at = now;
#ifdef VOLTA_FRAME_TRACE
        for (auto& slot : s.slots) slot.measured = 0;
#endif
    }
    // Keep the allocations through a quick off/on comparison only.
    if (!detach && now - s.suspended_at < 1000) return;
    unsigned count = 0;
    for (auto& slot : s.slots) {
        if (&slot == s.slot || !slot.retired || slot.late || slot.until == UINT64_MAX) continue;
        if (detach && !slot.available()) {
            const auto fence = slot.retired;
            const auto until = slot.until;
            guard.unlock();
            auto event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (event) {
                if (SUCCEEDED(fence->SetEventOnCompletion(until, event))) WaitForSingleObject(event, 2000);
                CloseHandle(event);
            }
            guard.lock();
            if (s.queue || &slot == s.slot || slot.retired != fence || slot.until != until) return;
        }
        if (!slot.available()) continue;
        released[count++] = std::move(slot);
        slot = Slot{};
    }
}

void suspend(ULONGLONG now) { stop_capture(false, now); }
void detach() { stop_capture(true, GetTickCount64()); }
} // namespace NrScheduler
