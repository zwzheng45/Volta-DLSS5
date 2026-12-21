#include "d3d12_bridge.h"
#include "gpu_resource_trace.h"
#ifdef VOLTA_FRAME_TRACE
#include "gpu_fault_trace.h"
#endif

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

template <class T>
void release(T*& p)
{
    if (p) p->Release();
    p = nullptr;
}

void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after,
                UINT subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES)
{
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = subresource;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    list->ResourceBarrier(1, &barrier);
}

// DXGI_FORMAT values of the back buffers that can be processed -> VD_FORMAT_*
int map_format(int format)
{
    switch (format) {
    case 87:    // B8G8R8A8_UNORM
    case 90:    // B8G8R8A8_TYPELESS
    case 91:    // B8G8R8A8_UNORM_SRGB
        return VD_FORMAT_BGRA8;
    case 27:    // R8G8B8A8_TYPELESS
    case 28:    // R8G8B8A8_UNORM
    case 29:    // R8G8B8A8_UNORM_SRGB
        return VD_FORMAT_RGBA8;
    case 23:    // R10G10B10A2_TYPELESS
    case 24:    // R10G10B10A2_UNORM
        return VD_FORMAT_RGB10A2;
    case 9:     // R16G16B16A16_TYPELESS
    case 10:    // R16G16B16A16_FLOAT
        return VD_FORMAT_RGBA16F;
    case DXGI_FORMAT_R11G11B10_FLOAT:
        return VD_FORMAT_R11G11B10F;
    default:
        return -1;
    }
}

// Each transfer comes in the formats it is defined for.
bool transfer_fits(int transfer, int format)
{
    switch (transfer) {
    case VD_TRANSFER_SDR: return format <= VD_FORMAT_RGB10A2;
    case VD_TRANSFER_PQ: return format == VD_FORMAT_RGB10A2;
    case VD_TRANSFER_SCENE: return format == VD_FORMAT_RGBA16F || format == VD_FORMAT_R11G11B10F;
    case VD_TRANSFER_SCRGB: return format == VD_FORMAT_RGBA16F;
    default: return false;
    }
}

const char* transfer_name(int transfer)
{
    if (transfer == VD_TRANSFER_SCENE) return "pre-exposed scene linear";
    return transfer == VD_TRANSFER_PQ ? "HDR10 (PQ, BT.2020)" : transfer == VD_TRANSFER_SCRGB ? "scRGB" : "SDR";
}

bool write_file(const std::wstring& path, const void* data, size_t bytes)
{
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, bytes, f) == bytes;
    std::fclose(f);
    return ok;
}

}  // namespace

void D3D12Bridge::log(const char* format, ...)
{
    if (!log_) return;
    char text[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    log_(text);
}

bool D3D12Bridge::init(VdEngine* engine, ID3D12Device* device, ID3D12CommandQueue* queue, BridgeLog log_function)
{
    shutdown();
    log_ = log_function;
    failed_ = false;
    const LUID luid = device->GetAdapterLuid();
    char engine_luid[8] = {};
    vd_device_luid(engine, engine_luid);
    if (std::memcmp(&luid, engine_luid, 8) != 0) {
        log("the game renders on another adapter than the one the network runs on (%s)", vd_device_name(engine));
        failed_ = true;
        return false;
    }
    engine_ = engine;
    device_ = device;
    device_->AddRef();
    queue_ = queue;
    queue_->AddRef();

    HRESULT hr = device_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence_));
    HANDLE handle = nullptr;
    if (SUCCEEDED(hr)) hr = device_->CreateSharedHandle(fence_, nullptr, GENERIC_ALL, nullptr, &handle);
    if (FAILED(hr)) {
        log("shared fence: 0x%08lx", static_cast<unsigned long>(hr));
        shutdown();
        failed_ = true;
        return false;
    }
    const int imported = vd_shared_import_fence(engine_, handle);
    CloseHandle(handle);
    if (imported) {
        log("importing the fence into CUDA: %s", vd_last_error());
        shutdown();
        failed_ = true;
        return false;
    }
    for (int i = 0; i < kRing && SUCCEEDED(hr); i++)
        hr = device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator), reinterpret_cast<void**>(&allocators_[i]));
    if (SUCCEEDED(hr))
        hr = device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators_[0], nullptr, __uuidof(ID3D12GraphicsCommandList),
                                        reinterpret_cast<void**>(&list_));
    if (FAILED(hr)) {
        log("command list: 0x%08lx", static_cast<unsigned long>(hr));
        shutdown();
        failed_ = true;
        return false;
    }
#ifdef VOLTA_FRAME_TRACE
    list_->SetName(L"Volta.D3D12.cudaCopy");
    fence_->SetName(L"Volta.D3D12.cudaFence");
#endif
    list_->Close();
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    plans_.clear();
    for (int i = 0; i < vd_plan_count(engine_); i++) {
        int w = 0, h = 0;
        vd_plan_size(engine_, i, &w, &h);
        plans_.emplace_back(w, h);
    }
    std::sort(plans_.begin(), plans_.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first > b.first; });
    if (plans_.empty()) {
        log("the pack has no processing resolutions");
        shutdown();
        failed_ = true;
        return false;
    }
    stop_ = false;
    armed_value_ = 0;
    watchdog_ = CreateThread(nullptr, 0, &D3D12Bridge::watchdog_entry, this, 0, nullptr);
    if (!event_ || !watchdog_) {
        log("could not start the shared fence watchdog");
        shutdown();
        failed_ = true;
        return false;
    }
    return true;
}

void D3D12Bridge::flush()
{
    if (fence_ && fence_value_) wait_for(fence_value_);
    reset_ = true;
}

void D3D12Bridge::shutdown()
{
    // The watchdog must still be able to unblock the final queue wait during teardown.
    if (fence_ && fence_value_) {
        while (!wait_for(fence_value_) && fence_->GetCompletedValue() != UINT64_MAX &&
               SUCCEEDED(device_->GetDeviceRemovedReason())) Sleep(10);
    }
    if (watchdog_) {
        stop_ = true;
        WaitForSingleObject(watchdog_, INFINITE);
        CloseHandle(watchdog_);
        watchdog_ = nullptr;
    }
    if (engine_) vd_shared_release(engine_);
    for (auto& buffer : buffers_) release(buffer);
    release(delta_);
    for (auto& source : motion_sources_) release(source);
    for (auto& source : depth_sources_) release(source);
    motion_bytes_ = 0;
    motion_active_ = motion_warning_ = false;
    depth_active_ = depth_warning_ = false;
    release(list_);
    for (auto& allocator : allocators_) release(allocator);
    release(fence_);
    release(queue_);
    release(device_);
    if (event_) CloseHandle(event_);
    event_ = nullptr;
    engine_ = nullptr;
    width_ = 0;
    height_ = 0;
    dxgi_format_ = 0;
    vd_format_ = -1;
    transfer_ = VD_TRANSFER_SDR;
    white_nits_ = 0.0f;
    unsupported_logged_ = false;
    plan_ = -1;
    fence_value_ = 0;
    for (auto& done : ring_done_) done = 0;
    reset_ = true;
    osd_dirty_ = true;
}

bool D3D12Bridge::wait_for(unsigned long long value)
{
    if (!value) return true;
    UINT64 completed = fence_->GetCompletedValue();
    if (completed < value) {
        // A previous event may wake this wait. Check the actual fence value before recycling anything.
        const ULONGLONG start = GetTickCount64();
        const bool armed = SUCCEEDED(fence_->SetEventOnCompletion(value, event_));
        while (completed < value && GetTickCount64() - start < 6500) {
            if (armed) WaitForSingleObject(event_, 100);
            else Sleep(1);
            completed = fence_->GetCompletedValue();
        }
    }
    if (completed >= value && completed != UINT64_MAX) return true;
    if (!failed_.exchange(true)) log(completed == UINT64_MAX ? "D3D12 device removed" : "shared fence timed out");
    return false;
}

// Releases the game's queue if CUDA never signals a frame (a device fault would otherwise hang the game).
unsigned long __stdcall D3D12Bridge::watchdog_entry(void* self)
{
    auto* bridge = static_cast<D3D12Bridge*>(self);
    while (!bridge->stop_) {
        Sleep(100);
#ifdef VOLTA_FRAME_TRACE
        // Present may never return after a device fault. Use the existing
        // observer, even during a pause when no CUDA wait is armed.
        if (FAILED(bridge->device_->GetDeviceRemovedReason())) {
            bridge->failed_ = true;
            gpu_fault_trace::removed(bridge->device_);
            break;
        }
#endif
        const unsigned long long value = bridge->armed_value_;
        if (!value || !bridge->fence_) continue;
        if (bridge->fence_->GetCompletedValue() >= value) {
            unsigned long long expected = value;
            bridge->armed_value_.compare_exchange_strong(expected, 0);
            continue;
        }
        if (GetTickCount64() - bridge->armed_tick_ > 5000) {
            bridge->fence_->Signal(value);
            bridge->failed_ = true;
            bridge->armed_value_ = 0;
            bridge->log("the network did not finish a frame within 5 s: DLSS 5 switched off");
        }
    }
    return 0;
}

bool D3D12Bridge::create_buffer(int slot, UINT64 bytes)
{
    D3D12_RESOURCE_DESC buffer{};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Width = bytes;
    buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = 1;
    buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    const D3D12_RESOURCE_ALLOCATION_INFO allocation = device_->GetResourceAllocationInfo(0, 1, &buffer);
    release(buffers_[slot]);
    HRESULT hr = device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &buffer, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                  __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffers_[slot]));
    HANDLE handle = nullptr;
    if (SUCCEEDED(hr)) hr = device_->CreateSharedHandle(buffers_[slot], nullptr, GENERIC_ALL, nullptr, &handle);
    if (FAILED(hr)) {
        log("shared buffer %d: 0x%08lx", slot, static_cast<unsigned long>(hr));
        failed_ = true;
        return false;
    }
    constexpr const char* labels[] = {"CUDA.input", "CUDA.output", "CUDA.motionDepth", "CUDA.delta"};
    gpu_resource_trace::tag(buffers_[slot], labels[slot]);
    const int imported = vd_shared_import_buffer(engine_, slot, handle, allocation.SizeInBytes, bytes);
    CloseHandle(handle);
    if (imported) {
        log("importing shared buffer %d into CUDA: %s", slot, vd_last_error());
        failed_ = true;
        return false;
    }
    return true;
}

bool D3D12Bridge::prepare_delta(VdSharedFrame& frame)
{
    const UINT w = UINT(work_width()), h = UINT(work_height());
    frame.delta_pitch = (w * 4 + 255u) & ~255u;
    if (delta_ && delta_->GetDesc().Width == w && delta_->GetDesc().Height == h) return true;
    if (!wait_for(fence_value_) || failed_) return false;
    release(delta_);
    if (!create_buffer(3, UINT64(h) * frame.delta_pitch)) return false;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = w;
    desc.Height = h;
    desc.MipLevels = desc.DepthOrArraySize = desc.SampleDesc.Count = 1;
    desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    if (SUCCEEDED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                  D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&delta_)))) {
        gpu_resource_trace::tag(delta_, "Scene.delta");
        return true;
    }
    log("cannot allocate the scene delta");
    return false;
}

bool D3D12Bridge::prepare_motion(const BridgeMotion& motion, VdSharedFrame& frame)
{
    if (motion.reset) reset_ = true;
    if (frame.temporal != VD_TEMPORAL_MOTION || !motion.texture) return true;
    const D3D12_RESOURCE_DESC desc = motion.texture->GetDesc();
    const bool fp16 = desc.Format == DXGI_FORMAT_R16G16_FLOAT;
    const bool fp32 = desc.Format == DXGI_FORMAT_R32G32_FLOAT;
    const bool supported = vd_shared_supports_motion(engine_) != 0;
    if (!supported || (!fp16 && !fp32) || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
        desc.SampleDesc.Count != 1 || desc.DepthOrArraySize != 1 || motion.x >= desc.Width || motion.y >= desc.Height ||
        motion.width > desc.Width - motion.x || motion.height > desc.Height - motion.y ||
        !std::isfinite(motion.scale_x) || !std::isfinite(motion.scale_y) ||
        !std::isfinite(motion.bias_x) || !std::isfinite(motion.bias_y)) {
        if (!motion_warning_) log(supported ? "invalid motion texture or subrectangle: using zero motion"
                                            : "the model pack lacks motion kernels: using zero motion");
        motion_warning_ = true;
        return true;
    }
    motion_warning_ = false;
    frame.motion_width = motion.width ? int(motion.width) : int(desc.Width - motion.x);
    frame.motion_height = motion.height ? int(motion.height) : int(desc.Height - motion.y);
    constexpr int alignment = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    frame.motion_pitch = (frame.motion_width * (fp16 ? 4 : 8) + alignment - 1) & ~(alignment - 1);
    frame.motion_format = fp16 ? VD_MOTION_RG16F : VD_MOTION_RG32F;
    frame.motion_scale_x = motion.scale_x;
    frame.motion_scale_y = motion.scale_y;
    frame.motion_bias_x = motion.bias_x;
    frame.motion_bias_y = motion.bias_y;
    // Slot 2 contains two independent copy footprints. Recompute the depth offset even if the allocation
    // still fits: render and motion-vector resolutions can change independently on every dispatch.
    UINT64 bytes = UINT64(frame.motion_pitch) * frame.motion_height;
    if (motion.depth && vd_shared_supports_depth(engine_)) {
        const D3D12_RESOURCE_DESC depth = motion.depth->GetDesc();
        if (depth.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && depth.DepthOrArraySize == 1 && depth.SampleDesc.Count == 1 &&
            (depth.Format == DXGI_FORMAT_R32_FLOAT || depth.Format == DXGI_FORMAT_R32_TYPELESS) &&
            !(depth.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) &&
            motion.depth_width <= depth.Width && motion.depth_height <= depth.Height &&
            std::isfinite(motion.depth_bias) && motion.depth_bias >= 0.0f) {
            constexpr UINT64 mask = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1;
            frame.depth_offset = (bytes + mask) & ~mask;
            frame.depth_width = motion.depth_width ? int(motion.depth_width) : int(depth.Width);
            frame.depth_height = motion.depth_height ? int(motion.depth_height) : int(depth.Height);
            frame.depth_pitch = (frame.depth_width * 4 + alignment - 1) & ~(alignment - 1);
            frame.depth_inverted = int(motion.depth_inverted);
            frame.depth_bias = motion.depth_bias;
            bytes = frame.depth_offset + UINT64(frame.depth_pitch) * frame.depth_height;
            depth_warning_ = false;
        } else if (!depth_warning_) {
            log("invalid depth texture, extent or projection: using motion without depth");
            depth_warning_ = true;
        }
    }
    if (bytes > motion_bytes_) {
        if (!wait_for(fence_value_) || failed_) return false;
        if (!create_buffer(2, bytes)) return false;
        motion_bytes_ = bytes;
    }
    return true;
}

void D3D12Bridge::copy_motion(const BridgeMotion& motion, const VdSharedFrame& frame, int slot)
{
    // Keep each source alive until its copy has retired. Slot reuse is fenced in process().
    auto copy = [&](ID3D12Resource*& retained, ID3D12Resource* texture, D3D12_RESOURCE_STATES state, UINT x, UINT y,
                    UINT64 offset, DXGI_FORMAT format, UINT w, UINT h, UINT pitch) {
        retained = texture;
        texture->AddRef();
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = texture;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = buffers_[2];
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = offset;
        dst.PlacedFootprint.Footprint = {format, w, h, 1, pitch};
        const D3D12_BOX box{x, y, 0, x + w, y + h, 1};
        const bool barrier = !(state & D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (barrier) transition(list_, texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE, 0);
        list_->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
        if (barrier) transition(list_, texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state, 0);
    };
    copy(motion_sources_[slot], motion.texture, motion.state, motion.x, motion.y, 0,
         frame.motion_format == VD_MOTION_RG16F ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R32G32_FLOAT,
         frame.motion_width, frame.motion_height, frame.motion_pitch);
    if (frame.depth_offset)
        copy(depth_sources_[slot], motion.depth, D3D12_RESOURCE_STATE_COMMON, 0, 0, frame.depth_offset, DXGI_FORMAT_R32_FLOAT,
             frame.depth_width, frame.depth_height, frame.depth_pitch);
}

// Swap-chain check only. Packed linear colour is accepted from scene adapters exclusively.
bool D3D12Bridge::supports_format(DXGI_FORMAT format) { return format != DXGI_FORMAT_R11G11B10_FLOAT && map_format(int(format)) >= 0; }

bool D3D12Bridge::ensure_layout(const D3D12_RESOURCE_DESC& desc, int wanted_transfer)
{
    const int format = map_format(int(desc.Format));
    if (format < 0 || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1) {
        if (!unsupported_logged_) log("back buffer format %d is not supported", int(desc.Format));
        unsupported_logged_ = true;
        return false;
    }
    const int transfer = wanted_transfer == BRIDGE_TRANSFER_AUTO ? (format == VD_FORMAT_RGBA16F ? VD_TRANSFER_SCRGB : VD_TRANSFER_SDR) : wanted_transfer;
    if (transfer != VD_TRANSFER_SDR && transfer != VD_TRANSFER_PQ && transfer != VD_TRANSFER_SCRGB && transfer != VD_TRANSFER_SCENE) {
        if (!unsupported_logged_) log("the colour space of the output is not supported (SDR, HDR10 and scRGB are)");
        unsupported_logged_ = true;
        return false;
    }
    if (!transfer_fits(transfer, format)) {
        if (!unsupported_logged_) log("a back buffer of format %d cannot hold %s", int(desc.Format), transfer_name(transfer));
        unsupported_logged_ = true;
        return false;
    }
    unsupported_logged_ = false;

    // processing resolution: the user's choice, else the largest plan that fits into the back buffer
    int wanted = plan_choice_;
    if (wanted < 0 || wanted >= int(plans_.size())) {
        wanted = int(plans_.size()) - 1;
        const int limit = std::min<int>(max_height_, int(desc.Height));
        for (size_t i = 0; i < plans_.size(); i++) {
            if (plans_[i].second <= limit && plans_[i].first <= int(desc.Width)) {
                wanted = int(i);
                break;
            }
        }
    }
    const bool same_size = desc.Width == width_ && desc.Height == height_ && buffers_[0] && buffers_[1];
    const bool same_layout = same_size && int(desc.Format) == dxgi_format_;
    if (same_layout && wanted == plan_ && transfer == transfer_) return true;

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 total = 0;
    bool replace = false;
    if (!same_layout) {
        D3D12_RESOURCE_DESC texture = desc;
        texture.MipLevels = 1;
        texture.DepthOrArraySize = 1;
        device_->GetCopyableFootprints(&texture, 0, 1, 0, &footprint, nullptr, nullptr, &total);
        if (!total || total == UINT64_MAX) return false;
        // Both imports map the buffer's logical Width in bytes. The active dump
        // may be smaller than that capacity after a change of pixel format.
        replace = !same_size || (total > buffer_bytes_ &&
                  (buffers_[0]->GetDesc().Width < total || buffers_[1]->GetDesc().Width < total));
    }
    // Copies capture their own footprint and CUDA takes per-launch arguments.
    // The ordered queue/stream fence chain already serializes reuse of the two
    // untyped buffers. Drain in-flight work only before replacing resources.
    if ((replace || wanted != plan_) && (!wait_for(fence_value_) || failed_)) return false;
    if (replace && (!create_buffer(0, total) || !create_buffer(1, total))) return false;
    if (!same_layout) {
        footprint_ = footprint;
        width_ = desc.Width;
        height_ = desc.Height;
        dxgi_format_ = int(desc.Format);
        vd_format_ = format;
        buffer_bytes_ = total;
    }
    if (wanted != plan_) {
        if (vd_select(engine_, plans_[size_t(wanted)].first, plans_[size_t(wanted)].second)) {
            log("selecting %dx%d: %s", plans_[size_t(wanted)].first, plans_[size_t(wanted)].second, vd_last_error());
            failed_ = true;
            return false;
        }
        plan_ = wanted;
    }
    transfer_ = transfer;
    log("back buffer %llux%u (format %d, pitch %u), processing at %dx%d, %s", width_, height_, dxgi_format_, footprint_.Footprint.RowPitch,
        plans_[size_t(plan_)].first, plans_[size_t(plan_)].second, transfer_name(transfer_));
    reset_ = true;
    if (!same_size) osd_dirty_ = true;      // the text size follows the back buffer
    return true;
}

bool D3D12Bridge::process(ID3D12Resource* backbuffer, const BridgeFrameOptions& options)
{
    if (!device_ || failed_) return false;
    const D3D12_RESOURCE_DESC desc = backbuffer->GetDesc();
    if (!ensure_layout(desc, options.transfer)) return false;
    if (osd_dirty_) upload_osd();
    const float white = transfer_ == VD_TRANSFER_SDR ? 0.0f : (options.white_nits > 0.0f ? options.white_nits : VD_DEFAULT_WHITE_NITS);
    if (white != white_nits_) {     // the history was made with another white
        white_nits_ = white;
        if (transfer_ != VD_TRANSFER_SCENE) reset_ = true;
    }
    const D3D12_RESOURCE_STATES state = options.state;

    VdSharedFrame frame{};
    frame.temporal = options.temporal;
    if (options.export_delta && !prepare_delta(frame)) return false;
    if (!prepare_motion(options.motion, frame)) return false;
    const bool has_motion = frame.motion_format != VD_MOTION_NONE;
    const bool has_depth = frame.depth_offset != 0;
    // Scene deltas keep their motion history through a depth-only interruption.
    if (motion_active_ != has_motion || (!options.export_delta && depth_active_ != has_depth)) reset_ = true;
    motion_active_ = has_motion;
    depth_active_ = has_depth;

    const int slot = int(frames_ % kRing);
    if (!wait_for(ring_done_[slot]) || failed_) return false;
    release(motion_sources_[slot]);
    release(depth_sources_[slot]);
    if (FAILED(allocators_[slot]->Reset()) || FAILED(list_->Reset(allocators_[slot], nullptr))) {
        log("command allocator reset failed: DLSS 5 switched off");
        failed_ = true;
        return false;
    }
    ID3D12CommandList* lists[1] = {list_};

    if (has_motion) copy_motion(options.motion, frame, slot);

    // back buffer -> shared source buffer
    // D3D11 interop textures promote from COMMON for each copy and decay back to it at the end of each
    // ExecuteCommandLists. An explicit COPY_DEST transition cannot span those two submissions.
    const bool implicit = state == D3D12_RESOURCE_STATE_COMMON && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
    if (!implicit) transition(list_, backbuffer, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION texture{};
    texture.pResource = backbuffer;
    texture.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    texture.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION shared{};
    shared.pResource = buffers_[0];
    shared.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    shared.PlacedFootprint = footprint_;
    list_->CopyTextureRegion(&shared, 0, 0, 0, &texture, nullptr);
    if (!implicit) transition(list_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    list_->Close();
    queue_->ExecuteCommandLists(1, lists);
    const unsigned long long ready = fence_value_ + 1;
    if (FAILED(queue_->Signal(fence_, ready))) {
        log("failed to signal source copy completion");
        failed_ = true;
        return false;
    }
    fence_value_ = ready;

    // the network, between two values of the shared fence
    const unsigned long long done = ready + 1;
    frame.width = int(width_);
    frame.height = int(height_);
    frame.pitch = int(footprint_.Footprint.RowPitch);
    frame.format = vd_format_;
    frame.wait_value = ready;
    frame.signal_value = done;
    frame.reset = reset_ ? 1 : 0;
    last_reset_ = frame.reset != 0;
    frame.split_x = options.split ? int(width_ / 2) : 0;
    last_split_x_ = frame.split_x;
    // a pending reset needs a network pass: the old delta belongs to another picture
    frame.mode = options.mode == VD_SHARED_REUSE && reset_ ? VD_SHARED_FULL : options.mode;
    last_mode_ = frame.mode;
    frame.osd_x = osd_x_;
    frame.osd_y = osd_y_;
    frame.transfer = transfer_;
    frame.white_nits = white_nits_;
    const int submitted = vd_shared_submit(engine_, &frame);

    // shared destination buffer -> back buffer
    list_->Reset(allocators_[slot], nullptr);
    if (submitted >= 0) {       // CUDA will signal `done`: the queue waits for it, the watchdog steps in if it never comes
        armed_tick_ = GetTickCount64();
        armed_value_ = done;
        if (FAILED(queue_->Wait(fence_, done))) {
            log("failed to queue the CUDA completion wait");
            failed_ = true;
            return false;
        }
    }
    if (submitted == 0) {
        if (options.export_delta) {
            // The private scene stays pristine. Only the packed delta goes to next frame's
            // graphics pass, on this same direct queue, after the existing CUDA completion wait.
            D3D12_TEXTURE_COPY_LOCATION dst{};
            dst.pResource = delta_;
            dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            shared.pResource = buffers_[3];
            shared.PlacedFootprint = {};
            shared.PlacedFootprint.Footprint = {DXGI_FORMAT_R10G10B10A2_UNORM, UINT(work_width()), UINT(work_height()), 1, frame.delta_pitch};
            transition(list_, delta_, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            list_->CopyTextureRegion(&dst, 0, 0, 0, &shared, nullptr);
            transition(list_, delta_, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        } else {
            shared.pResource = buffers_[1];
            list_->CopyTextureRegion(&texture, 0, 0, 0, &shared, nullptr);
        }
    } else {
        log("frame not processed: %s: DLSS 5 switched off", vd_last_error());
        failed_ = true;
    }
    if (!implicit) transition(list_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, state);
    list_->Close();
    queue_->ExecuteCommandLists(1, lists);
    const unsigned long long finished = done + 1;
    if (FAILED(queue_->Signal(fence_, finished))) {
        log("failed to signal result copy completion");
        failed_ = true;
        return false;
    }
    fence_value_ = finished;
    ring_done_[slot] = finished;
    frames_++;
    if (submitted == 0 && frame.mode == VD_SHARED_FULL) reset_ = false;
    return submitted == 0;
}

void D3D12Bridge::set_osd(const std::wstring& text)
{
    if (text == osd_text_) return;
    osd_text_ = text;
    osd_dirty_ = true;
}

// Renders the text with GDI (white on a dark translucent panel) and hands the bitmap to the runtime.
void D3D12Bridge::upload_osd()
{
    osd_dirty_ = false;
    if (osd_text_.empty() || !height_) {
        vd_shared_set_osd(engine_, nullptr, 0, 0);
        return;
    }
    const int font_px = std::clamp(int(height_) / 48, 14, 60);
    const int pad = font_px / 2;
    HDC dc = CreateCompatibleDC(nullptr);
    if (!dc) return;
    HFONT font = CreateFontW(-font_px, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                             ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    HGDIOBJ old_font = font ? SelectObject(dc, font) : nullptr;
    RECT box{0, 0, 0, 0};
    DrawTextW(dc, osd_text_.c_str(), -1, &box, DT_CALCRECT | DT_NOPREFIX);
    const int w = std::clamp<int>(int(box.right) + 2 * pad, 16, std::min<int>(2048, int(width_)));
    const int h = std::clamp<int>(int(box.bottom) + pad, 8, std::min<int>(int(VD_OSD_MAX_PIXELS) / w, int(height_)));
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = w;
    info.bmiHeader.biHeight = -h;       // top-down
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HBITMAP bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (bitmap && bits) {
        HGDIOBJ old_bitmap = SelectObject(dc, bitmap);
        const size_t count = size_t(w) * size_t(h);
        std::memset(bits, 0, count * 4);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, RGB(255, 255, 255));
        RECT area{pad, pad / 2, w - pad, h};
        DrawTextW(dc, osd_text_.c_str(), -1, &area, DT_NOPREFIX);
        GdiFlush();
        auto* pixels = static_cast<unsigned*>(bits);
        constexpr unsigned kPanel = 150;        // opacity of the dark panel behind the text
        for (size_t i = 0; i < count; i++) {
            const unsigned coverage = (pixels[i] >> 8) & 255u;
            const unsigned alpha = kPanel + (255u - kPanel) * coverage / 255u;
            pixels[i] = (alpha << 24) | (coverage << 16) | (coverage << 8) | coverage;       // premultiplied
        }
        if (vd_shared_set_osd(engine_, pixels, w, h)) log("text bitmap: %s", vd_last_error());
        SelectObject(dc, old_bitmap);
    }
    if (bitmap) DeleteObject(bitmap);
    if (old_font) SelectObject(dc, old_font);
    if (font) DeleteObject(font);
    DeleteDC(dc);
    osd_x_ = osd_y_ = std::max(8, int(height_) / 60);
}

bool D3D12Bridge::dump(const std::wstring& directory)
{
    if (!engine_ || !buffers_[0] || plan_ < 0) return false;
    CreateDirectoryW(directory.c_str(), nullptr);
    const size_t full_bytes = static_cast<size_t>(buffer_bytes_);
    const size_t work_bytes = size_t(work_width()) * size_t(work_height()) * 4;
    std::vector<unsigned char> data(full_bytes, 0);
    std::vector<unsigned char> work(work_bytes, 0);
    bool ok = vd_debug_read(engine_, 0, data.data(), buffer_bytes_) == 0 && write_file(directory + L"\\source.raw", data.data(), data.size());
    ok = ok && vd_debug_read(engine_, 1, data.data(), buffer_bytes_) == 0 && write_file(directory + L"\\result.raw", data.data(), data.size());
    ok = ok && vd_debug_read(engine_, 2, work.data(), work_bytes) == 0 && write_file(directory + L"\\work.bgra", work.data(), work.size());
    ok = ok && vd_debug_read(engine_, 3, work.data(), work_bytes) == 0 && write_file(directory + L"\\delta.r10", work.data(), work.size());
    if (motion_active_) {
        std::vector<unsigned char> uv(work_bytes * 2);
        ok = ok && vd_debug_read(engine_, 4, uv.data(), uv.size()) == 0 && write_file(directory + L"\\motion.f32", uv.data(), uv.size());
    }
    // width height pitch format work-width work-height split-x transfer white (thousandths of a nit) mode motion depth
    char meta[200];
    const int n = std::snprintf(meta, sizeof(meta), "%llu %u %u %d %d %d %d %d %d %d %d %d\n", width_, height_, footprint_.Footprint.RowPitch,
                                vd_format_, work_width(), work_height(), last_split_x_, transfer_, int(white_nits_ * 1000.0f + 0.5f),
                                last_mode_, int(motion_active_), int(depth_active_ && last_mode_ != VD_SHARED_BYPASS));
    ok = ok && write_file(directory + L"\\meta.txt", meta, size_t(n));
    if (!ok) log("dump failed: %s", vd_last_error());
    return ok;
}
