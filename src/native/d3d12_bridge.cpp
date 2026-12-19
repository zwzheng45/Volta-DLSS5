#include "d3d12_bridge.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace {

template <class T>
void release(T*& p)
{
    if (p) p->Release();
    p = nullptr;
}

void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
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
    default:
        return -1;
    }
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
    return true;
}

void D3D12Bridge::flush()
{
    if (fence_ && fence_value_) wait_for(fence_value_, 2000);
    reset_ = true;
}

void D3D12Bridge::shutdown()
{
    if (watchdog_) {
        stop_ = true;
        WaitForSingleObject(watchdog_, 2000);
        CloseHandle(watchdog_);
        watchdog_ = nullptr;
    }
    if (fence_ && fence_value_) wait_for(fence_value_, 2000);
    if (engine_) vd_shared_release(engine_);
    for (auto& buffer : buffers_) release(buffer);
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
    plan_ = -1;
    fence_value_ = 0;
    for (auto& done : ring_done_) done = 0;
    reset_ = true;
    osd_dirty_ = true;
}

void D3D12Bridge::wait_for(unsigned long long value, unsigned timeout_ms)
{
    if (!fence_ || fence_->GetCompletedValue() >= value) return;
    if (SUCCEEDED(fence_->SetEventOnCompletion(value, event_))) WaitForSingleObject(event_, timeout_ms);
}

// Releases the game's queue if CUDA never signals a frame (a device fault would otherwise hang the game).
unsigned long __stdcall D3D12Bridge::watchdog_entry(void* self)
{
    auto* bridge = static_cast<D3D12Bridge*>(self);
    while (!bridge->stop_) {
        Sleep(100);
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

bool D3D12Bridge::ensure_layout(const D3D12_RESOURCE_DESC& desc)
{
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
    const bool same_layout = desc.Width == width_ && desc.Height == height_ && int(desc.Format) == dxgi_format_ && buffers_[0];
    if (same_layout && wanted == plan_) return true;
    if (fence_value_) wait_for(fence_value_, 2000);

    if (!same_layout) {
        const int format = map_format(int(desc.Format));
        if (format < 0 || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1) {
            if (!unsupported_logged_) log("back buffer format %d is not supported (HDR output?)", int(desc.Format));
            unsupported_logged_ = true;
            return false;
        }
        unsupported_logged_ = false;
        D3D12_RESOURCE_DESC texture = desc;
        texture.MipLevels = 1;
        texture.DepthOrArraySize = 1;
        UINT64 total = 0;
        device_->GetCopyableFootprints(&texture, 0, 1, 0, &footprint_, nullptr, nullptr, &total);
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = total;
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        const D3D12_RESOURCE_ALLOCATION_INFO allocation = device_->GetResourceAllocationInfo(0, 1, &buffer);
        for (int i = 0; i < 2; i++) {
            release(buffers_[i]);
            HRESULT hr = device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &buffer, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                          __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffers_[i]));
            HANDLE handle = nullptr;
            if (SUCCEEDED(hr)) hr = device_->CreateSharedHandle(buffers_[i], nullptr, GENERIC_ALL, nullptr, &handle);
            if (FAILED(hr)) {
                log("shared buffer: 0x%08lx", static_cast<unsigned long>(hr));
                failed_ = true;
                return false;
            }
            const int imported = vd_shared_import_buffer(engine_, i, handle, allocation.SizeInBytes, total);
            CloseHandle(handle);
            if (imported) {
                log("importing a shared buffer into CUDA: %s", vd_last_error());
                failed_ = true;
                return false;
            }
        }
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
    log("back buffer %llux%u (format %d, pitch %u), processing at %dx%d", width_, height_, dxgi_format_, footprint_.Footprint.RowPitch,
        plans_[size_t(plan_)].first, plans_[size_t(plan_)].second);
    reset_ = true;
    osd_dirty_ = true;      // the text size follows the back buffer
    return true;
}

bool D3D12Bridge::process(ID3D12Resource* backbuffer, const BridgeFrameOptions& options)
{
    if (!device_ || failed_) return false;
    const D3D12_RESOURCE_DESC desc = backbuffer->GetDesc();
    if (!ensure_layout(desc)) return false;
    if (osd_dirty_) upload_osd();

    const int slot = int(frames_ % kRing);
    wait_for(ring_done_[slot], 2000);
    if (FAILED(allocators_[slot]->Reset()) || FAILED(list_->Reset(allocators_[slot], nullptr))) {
        log("command allocator reset failed: DLSS 5 switched off");
        failed_ = true;
        return false;
    }
    ID3D12CommandList* lists[1] = {list_};

    // back buffer -> shared source buffer
    transition(list_, backbuffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION texture{};
    texture.pResource = backbuffer;
    texture.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    texture.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION shared{};
    shared.pResource = buffers_[0];
    shared.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    shared.PlacedFootprint = footprint_;
    list_->CopyTextureRegion(&shared, 0, 0, 0, &texture, nullptr);
    transition(list_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    list_->Close();
    queue_->ExecuteCommandLists(1, lists);
    const unsigned long long ready = ++fence_value_;
    queue_->Signal(fence_, ready);

    // the network, between two values of the shared fence
    const unsigned long long done = ++fence_value_;
    VdSharedFrame frame{};
    frame.width = int(width_);
    frame.height = int(height_);
    frame.pitch = int(footprint_.Footprint.RowPitch);
    frame.format = vd_format_;
    frame.wait_value = ready;
    frame.signal_value = done;
    frame.temporal = options.temporal;
    frame.reset = reset_ ? 1 : 0;
    frame.split_x = options.split ? int(width_ / 2) : 0;
    last_split_x_ = frame.split_x;
    // a pending reset needs a network pass: the old delta belongs to another picture
    frame.mode = options.mode == VD_SHARED_REUSE && reset_ ? VD_SHARED_FULL : options.mode;
    frame.osd_x = osd_x_;
    frame.osd_y = osd_y_;
    const int submitted = vd_shared_submit(engine_, &frame);

    // shared destination buffer -> back buffer
    list_->Reset(allocators_[slot], nullptr);
    if (submitted >= 0) {       // CUDA will signal `done`: the queue waits for it, the watchdog steps in if it never comes
        armed_tick_ = GetTickCount64();
        armed_value_ = done;
        queue_->Wait(fence_, done);
    }
    if (submitted == 0) {
        shared.pResource = buffers_[1];
        list_->CopyTextureRegion(&texture, 0, 0, 0, &shared, nullptr);
    } else {
        log("frame not processed: %s: DLSS 5 switched off", vd_last_error());
        failed_ = true;
    }
    transition(list_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
    list_->Close();
    queue_->ExecuteCommandLists(1, lists);
    const unsigned long long finished = ++fence_value_;
    queue_->Signal(fence_, finished);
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
    char meta[160];
    const int n = std::snprintf(meta, sizeof(meta), "%llu %u %u %d %d %d %d\n", width_, height_, footprint_.Footprint.RowPitch, vd_format_, work_width(),
                                work_height(), last_split_x_);
    ok = ok && write_file(directory + L"\\meta.txt", meta, size_t(n));
    if (!ok) log("dump failed: %s", vd_last_error());
    return ok;
}
