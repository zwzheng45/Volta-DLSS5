// Runs the Volta DLSS-NR engine on D3D12 back buffers without leaving the GPU: the back buffer is copied into a
// committed buffer that CUDA has imported, the network writes the result into a second shared buffer, and that
// is copied back before the frame is presented. A shared fence orders the two APIs.
#pragma once
#ifndef WIDL_EXPLICIT_AGGREGATE_RETURNS
#define WIDL_EXPLICIT_AGGREGATE_RETURNS     // MinGW headers: aggregate-returning COM methods as MSVC lays them out
#endif
#include <d3d12.h>

#include <atomic>
#include <string>
#include <utility>
#include <vector>

#include "vdlss.h"

typedef void (*BridgeLog)(const char* message);

struct BridgeFrameOptions {
    int temporal = VD_TEMPORAL_ZERO;
    int mode = VD_SHARED_FULL;  // VD_SHARED_BYPASS: only the text is drawn; VD_SHARED_REUSE: the last delta again
    bool split = false;         // left half unprocessed, for comparison
};

class D3D12Bridge {
public:
    ~D3D12Bridge() { shutdown(); }

    // `queue` is the queue the swap chain presents with; the engine must run on the adapter of `device`.
    bool init(VdEngine* engine, ID3D12Device* device, ID3D12CommandQueue* queue, BridgeLog log);
    void flush();
    void shutdown();
    bool ready() const { return device_ != nullptr && !failed_; }
    bool failed() const { return failed_; }
    ID3D12CommandQueue* queue() const { return queue_; }

    // Inserts the DLSS 5 pass for a back buffer that is in the PRESENT state, just before it is presented.
    // Returns false when the frame was left untouched.
    bool process(ID3D12Resource* backbuffer, const BridgeFrameOptions& options);

    // Processing resolution: an index into plans() (largest first), or -1 for the largest one that fits.
    void set_plan_choice(int index) { plan_choice_ = index; }
    int plan_choice() const { return plan_choice_; }
    void set_max_height(int height) { max_height_ = height; }
    const std::vector<std::pair<int, int>>& plans() const { return plans_; }
    int plan() const { return plan_; }
    int work_width() const { return plan_ >= 0 ? plans_[size_t(plan_)].first : 0; }
    int work_height() const { return plan_ >= 0 ? plans_[size_t(plan_)].second : 0; }
    unsigned long long width() const { return width_; }
    unsigned height() const { return height_; }
    int dxgi_format() const { return dxgi_format_; }
    void request_reset() { reset_ = true; }
    unsigned long long frames() const { return frames_; }
    // GPU time of the last finished network pass, in milliseconds.
    double gpu_ms() const { return engine_ ? vd_gpu_ms(engine_) : 0.0; }

    // Text drawn into the top left corner of the following frames (lines separated by \n); empty: none.
    void set_osd(const std::wstring& text);

    // Testing: source.raw, result.raw, work.bgra, delta.r10 and meta.txt of the frame processed last.
    bool dump(const std::wstring& directory);

private:
    static constexpr int kRing = 4;
    bool ensure_layout(const D3D12_RESOURCE_DESC& desc);
    void upload_osd();
    void wait_for(unsigned long long value, unsigned timeout_ms);
    void log(const char* format, ...);
    static unsigned long __stdcall watchdog_entry(void* self);

    VdEngine* engine_ = nullptr;
    ID3D12Device* device_ = nullptr;
    ID3D12CommandQueue* queue_ = nullptr;
    ID3D12Fence* fence_ = nullptr;
    ID3D12CommandAllocator* allocators_[kRing] = {};
    ID3D12GraphicsCommandList* list_ = nullptr;
    ID3D12Resource* buffers_[2] = {};
    void* event_ = nullptr;
    BridgeLog log_ = nullptr;
    unsigned long long fence_value_ = 0;
    unsigned long long ring_done_[kRing] = {};
    unsigned long long frames_ = 0;

    unsigned long long width_ = 0;
    unsigned height_ = 0;
    int dxgi_format_ = 0;
    int vd_format_ = -1;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint_{};
    unsigned long long buffer_bytes_ = 0;
    int last_split_x_ = 0;
    bool unsupported_logged_ = false;

    std::vector<std::pair<int, int>> plans_;
    int plan_ = -1;
    int plan_choice_ = -1;
    int max_height_ = 1080;
    bool reset_ = true;
    bool failed_ = false;

    std::wstring osd_text_;
    bool osd_dirty_ = false;
    int osd_x_ = 0, osd_y_ = 0;

    // A frame whose completion CUDA has to signal; the watchdog releases the queue if that never happens.
    void* watchdog_ = nullptr;
    std::atomic<unsigned long long> armed_value_{0};
    std::atomic<unsigned long long> armed_tick_{0};
    std::atomic<bool> stop_{false};
};
