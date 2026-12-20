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

// What the back buffer's values mean, for the caller that knows the swap chain's colour space.
// BRIDGE_TRANSFER_AUTO goes by the format alone: a float back buffer is scRGB (DXGI allows nothing else), every
// other one is taken for SDR - an HDR10 swap chain looks the same as a 10-bit SDR one and has to be named.
// BRIDGE_TRANSFER_UNSUPPORTED is for a colour space that cannot be processed (HLG, limited range): the frame is
// left alone and the reason logged once.
enum { BRIDGE_TRANSFER_AUTO = -1, BRIDGE_TRANSFER_UNSUPPORTED = -2 };

// Optional current-to-previous motion texture. The caller orders its writes before process() on the
// presentation queue. A zero extent selects the rest of the texture from (x,y). Scales convert to UV.
struct BridgeMotion {
    ID3D12Resource* texture = nullptr;
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    unsigned x = 0, y = 0, width = 0, height = 0;
    float scale_x = 1.0f, scale_y = 1.0f;
    float bias_x = 0.0f, bias_y = 0.0f;
    bool reset = false;
    // Optional perspective device depth in COMMON, starting at (0,0). The near plane maps
    // to one for inverted depth. Adding near/(far-near) after orientation gives inverse Z.
    ID3D12Resource* depth = nullptr;
    unsigned depth_width = 0, depth_height = 0; // 0 selects the texture's full extent on that axis
    float depth_bias = 0.0f;
    bool depth_inverted = false;
};

struct BridgeFrameOptions {
    int temporal = VD_TEMPORAL_ZERO;
    int mode = VD_SHARED_FULL;  // VD_SHARED_BYPASS: only the text is drawn; VD_SHARED_REUSE: the last delta again
    bool split = false;         // left half unprocessed, for comparison
    int transfer = BRIDGE_TRANSFER_AUTO;    // or VD_TRANSFER_*
    float white_nits = 0.0f;    // HDR: the reference white; <= 0: VD_DEFAULT_WHITE_NITS
    // The state the resource is in when process() is called and is left in. PRESENT for a back buffer that is
    // about to be presented, RENDER_TARGET in the middle of ReShade's effects.
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_PRESENT;
    BridgeMotion motion{};
    bool export_delta = false;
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

    // Inserts the DLSS 5 pass for a back buffer (or another texture of a supported format) that is in the state
    // options.state: its content is replaced by the processed picture on the queue, in order with what was
    // executed there before. Returns false when the frame was left untouched.
    bool process(ID3D12Resource* backbuffer, const BridgeFrameOptions& options);
    static bool supports_format(DXGI_FORMAT format);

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
    int transfer() const { return transfer_; }      // VD_TRANSFER_* of the frame processed last
    float white_nits() const { return white_nits_; }
    bool motion_active() const { return motion_active_; }
    bool depth_active() const { return depth_active_; }
    ID3D12Resource* delta() const { return delta_; } // COMMON, ordered on queue() after a successful export
    void request_reset() { reset_ = true; }
    unsigned long long frames() const { return frames_; }
    bool last_reset() const { return last_reset_; }
    int last_mode() const { return last_mode_; }
    // GPU time of the last finished network pass, in milliseconds.
    double gpu_ms() const { return engine_ ? vd_gpu_ms(engine_) : 0.0; }

    // Text drawn into the top left corner of the following frames (lines separated by \n); empty: none.
    void set_osd(const std::wstring& text);

    // Testing: source.raw, result.raw, work.bgra, delta.r10, optional motion.f32 and meta.txt of the last frame.
    bool dump(const std::wstring& directory);

private:
    static constexpr int kRing = 4;
    bool ensure_layout(const D3D12_RESOURCE_DESC& desc, int transfer);
    bool create_buffer(int slot, UINT64 bytes);
    bool prepare_delta(VdSharedFrame& frame);
    bool prepare_motion(const BridgeMotion& motion, VdSharedFrame& frame);
    void copy_motion(const BridgeMotion& motion, const VdSharedFrame& frame, int slot);
    void upload_osd();
    bool wait_for(unsigned long long value);
    void log(const char* format, ...);
    static unsigned long __stdcall watchdog_entry(void* self);

    VdEngine* engine_ = nullptr;
    ID3D12Device* device_ = nullptr;
    ID3D12CommandQueue* queue_ = nullptr;
    ID3D12Fence* fence_ = nullptr;
    ID3D12CommandAllocator* allocators_[kRing] = {};
    ID3D12GraphicsCommandList* list_ = nullptr;
    ID3D12Resource* buffers_[4] = {};
    ID3D12Resource* delta_ = nullptr;
    ID3D12Resource* motion_sources_[kRing] = {};
    ID3D12Resource* depth_sources_[kRing] = {};
    UINT64 motion_bytes_ = 0; // slot 2 capacity, including the optional depth image
    bool motion_active_ = false;
    bool motion_warning_ = false;
    bool depth_active_ = false;
    bool depth_warning_ = false;
    void* event_ = nullptr;
    BridgeLog log_ = nullptr;
    unsigned long long fence_value_ = 0;
    unsigned long long ring_done_[kRing] = {};
    unsigned long long frames_ = 0;

    unsigned long long width_ = 0;
    unsigned height_ = 0;
    int dxgi_format_ = 0;
    int vd_format_ = -1;
    int transfer_ = VD_TRANSFER_SDR;
    float white_nits_ = 0.0f;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint_{};
    unsigned long long buffer_bytes_ = 0;
    int last_split_x_ = 0;
    int last_mode_ = VD_SHARED_FULL;
    bool last_reset_ = false;
    bool unsupported_logged_ = false;

    std::vector<std::pair<int, int>> plans_;
    int plan_ = -1;
    int plan_choice_ = -1;
    int max_height_ = 1080;
    bool reset_ = true;
    std::atomic<bool> failed_{false};

    std::wstring osd_text_;
    bool osd_dirty_ = false;
    int osd_x_ = 0, osd_y_ = 0;

    // A frame whose completion CUDA has to signal; the watchdog releases the queue if that never happens.
    void* watchdog_ = nullptr;
    std::atomic<unsigned long long> armed_value_{0};
    std::atomic<unsigned long long> armed_tick_{0};
    std::atomic<bool> stop_{false};
};
