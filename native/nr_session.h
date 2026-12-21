// Drives the DLSS 5 pass for one process, independent of how the frames are reached: the caller tells of every
// frame a swap chain presents and says where in that frame the pass is to run, the session owns the engine and
// the D3D11/D3D12 bridges. Used by the ReShade add-on (addon.cpp).
#pragma once
#ifndef WIDL_EXPLICIT_AGGREGATE_RETURNS
#define WIDL_EXPLICIT_AGGREGATE_RETURNS
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include <atomic>
#include <string>
#include <utility>
#include <vector>

#include "d3d11_bridge.h"
#include "vdlss.h"
#include "upscale_frame.h"
#include "nr_input.h"
#ifdef VOLTA_FRAME_TRACE
#include "scene_apply.h"
#endif

enum NrView { NR_VIEW_RESULT = 0, NR_VIEW_ORIGINAL = 1, NR_VIEW_SPLIT = 2 };

// The colour space of the picture, as far as it matters here: SDR (sRGB), HDR10 (ST.2084 with BT.2020
// primaries), scRGB (linear, 1.0 = 80 nits), or something else that cannot be processed (HLG).
enum NrColorSpace { NR_COLOR_SDR = 0, NR_COLOR_HDR10 = 1, NR_COLOR_SCRGB = 2, NR_COLOR_OTHER = 3 };

struct NrPassSettings {
    bool follow = true;
    bool customized = false;        // retain a previous custom look while following pass 1
    int style = 0, skin = 100;
    float tone = 1.0f, structure = 1.0f;
};

struct NrSettings {
    int route = NR_AUTO, position = NR_AUTOPOS;
    bool enabled = true;
    int view = NR_VIEW_RESULT;
    float intensity = 1.0f;         // 0..1: blend between the game's picture and the network's
    float tone = 1.0f;              // 0..1: local tone strength
    float structure = 1.0f;         // 0..1: local structure strength
    int style = 0;                  // 0 standard, 1 natural, 2 cinematic
    int skin = 100, passes = 1;     // skin 0..100, real network passes 1..4
    float edit_strength = 1.0f;     // 0..2, applied to each pass
    float delta_passes = 0.0f;      // 0..3 extra copies of the final pass's change
    NrPassSettings extra[3]{};      // passes 2..4
    int width = 0, height = 0;      // processing resolution; 0: the largest one that fits
    int max_height = 1080;          // upper bound of the automatic choice
    int reuse = 0;                  // frames that apply the last delta again after each network pass
    int temporal = VD_TEMPORAL_MOTION;  // automatic: zero motion without a compatible provider
    bool fixed_noise = false;       // testing: the same noise pattern every frame
    // HDR output: the light, in nits, that the network sees as white (the game's paper white). 0: automatic,
    // 203 nits - or 80 for scRGB on a display that is not in HDR mode, where 1.0 is the display's white.
    float hdr_white = 0.0f;
};

enum NrState {
    NR_IDLE = 0,            // no compatible swap chain seen yet
    NR_LOADING,             // the model pack is being loaded
    NR_ENGINE_FAILED,       // message says why; retry() starts over
    NR_WAITING,             // engine ready, no frame presented yet
    NR_WRONG_ADAPTER,       // the game renders on another GPU than the network runs on
    NR_UNSUPPORTED,         // a colour space or a back buffer format that cannot be processed
    NR_BRIDGE_FAILED,       // message says why; retry() attaches again
    NR_STANDBY,             // set_standby(): something else processes this game
    NR_ACTIVE,
};

// Borrowed native objects for one ReShade callback. D3D11 uses the immediate context of its device.
struct NrTarget {
    IDXGISwapChain* chain = nullptr;
    ID3D11Device* device11 = nullptr;
    ID3D12Device* device12 = nullptr;
    ID3D12CommandQueue* queue12 = nullptr;
};

struct NrStatus {
    int route = NR_AUTO, backend = NR_AUTO, stage = NR_BEFORE_FX;
    int active_route = NR_AUTO, history_input = NR_AUTO, history_backend = NR_AUTO;
    unsigned observed_mw = 0, observed_mh = 0;
    unsigned render_w = 0, render_h = 0, output_w = 0, output_h = 0;
    int frame_generation = -1;
    bool bound_input = false;
#ifdef VOLTA_FRAME_TRACE
    SceneMetrics metrics;
    int raw_route = NR_AUTO, raw_backend = NR_AUTO;
    std::string raw_reason;
    unsigned dispatch_flags = 0, motion_format = 0, color_format = 0, output_format = 0;
    unsigned texture_w = 0, texture_h = 0, depth_format = 0;
    uintptr_t submit_queue = 0;
#endif
    bool paused = false, scene_applied = false, scene_depth = false;
    bool reset = false;
    int mode = VD_SHARED_FULL;
    unsigned long long token = 0, delta_source = 0;
    std::string route_reason;
    int api = 0;                   // 11 or 12
    bool motion = false;
    bool depth = false;
    NrState state = NR_IDLE;
    std::string message;            // the reason of a failure or of the standby, or empty
    std::string device;             // name of the CUDA device
    unsigned back_width = 0, back_height = 0;
    int back_format = 0;            // DXGI_FORMAT
    int color_space = NR_COLOR_SDR; // NrColorSpace of the frames
    float white_nits = 0.0f;        // HDR: the reference white in use
    int work_width = 0, work_height = 0;
    double gpu_ms = 0.0;            // device time of the last network pass
    double display_ms = 0.0;        // rolling display interval for the HUD
    double fps = 0.0;               // presented frames per second
    unsigned long long frames = 0;  // frames the bridge processed
    std::vector<std::pair<int, int>> plans;     // processing resolutions of the pack, largest first
};

typedef void (*NrLog)(int level, const char* message);      // level: 1 error, 2 warning, 3 info

class NrSession {
public:
    NrSession() = default;
    NrSession(const NrSession&) = delete;
    NrSession& operator=(const NrSession&) = delete;

    void set_log(NrLog log) { log_ = log; }

    // Loads the pack on a background thread. Does nothing and returns false if that was done before (also if
    // it failed: see retry).
    bool start_engine(const std::wstring& pack_path);

    // Once for every frame a swap chain is about to present, before anything is done to that frame: picks the
    // swap chain to work on and keeps the statistics. `space`: the swap chain's colour space (a float back
    // buffer is scRGB whatever is said here). Returns whether process() is wanted for this frame.
    bool on_present(const NrTarget& target, NrColorSpace space);
    // The pass itself, on the current back buffer of that swap chain, which is in `state` and is left in it.
    // To be called once per frame for which on_present returned true, at the point of the frame where DLSS 5
    // is to act; what was submitted to `queue` before is in the picture, what comes later sees the result.
    // A second call for the same frame does nothing.
    void process(const NrTarget& target, D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_PRESENT);
    // Before the swap chain's buffers are released (resize) or the swap chain itself goes away.
    void on_swapchain_release(IDXGISwapChain* swapchain, bool resize);
    // Waits for the loader thread and releases everything. Not to be called while the process is terminating.
    void shutdown();

    // A non-empty `reason`: something else processes this game. The bridge is released with the next frame
    // and the frames pass untouched until this is called with nullptr.
    void set_standby(const char* reason);
    // After NR_ENGINE_FAILED: loads `pack_path` again. After NR_BRIDGE_FAILED: attaches again with the next frame.
    void retry(const std::wstring& pack_path);

    NrSettings settings() const;
    void set_settings(const NrSettings& settings);
    NrStatus status() const;
    bool using_present() const;

    // The next processed frame is written to `directory`\frameNNN.
    void request_dump(const std::wstring& directory);
    // Testing: the processed frame with this index (counted from 0) is written to `directory` itself.
    void set_auto_dump(const std::wstring& directory, int frame);
    // Index of the last manual dump, or -1.
    long last_dump() const { return dumps_.load() - 1; }

private:
    static unsigned long __stdcall loader_entry(void* self);
    static void bridge_log(const char* message);
    void log(int level, const char* format, ...);
    bool apply_params();
    void fail_locked(NrState state, const std::string& message);
    void detach_locked();
    float white_for(IDXGISwapChain* swapchain, int transfer, unsigned long long now);

    NrLog log_ = nullptr;

    SRWLOCK control_ = SRWLOCK_INIT;            // start_engine, retry and shutdown, one at a time
    std::wstring pack_path_;
    void* loader_ = nullptr;
    std::atomic<bool> started_{false};
    std::atomic<bool> stopping_{false};
    std::atomic<bool> engine_ready_{false};
    VdEngine* engine_ = nullptr;
    char engine_luid_[8] = {};

    mutable SRWLOCK lock_ = SRWLOCK_INIT;       // everything below
    NrSettings settings_;
    bool params_dirty_ = true;
    NrStatus status_;
    NrInputTracker inputs_;
    bool standby_ = false;
    std::string standby_reason_;
    D3D12Bridge bridge_;
    D3D11Bridge bridge11_;
    bool attached_ = false;                     // the bridge was set up for `active_` and has not failed since
    ID3D12CommandQueue* attached_queue_ = nullptr;      // identity only
    bool frame_pending_ = false;                // on_present wants process() for the frame of `active_`
    NrColorSpace frame_space_ = NR_COLOR_SDR;
    IDXGISwapChain* active_ = nullptr;         // identity only, never dereferenced
    unsigned active_width_ = 0, active_height_ = 0;
    unsigned long long active_tick_ = 0;
    unsigned long long presents_ = 0;
    unsigned long long fps_tick_ = 0, fps_presents_ = 0;
    ULONGLONG timing_tick_ = 0;
    double timing_sum_ = 0.0;
    unsigned timing_count_ = 0;
    unsigned long long display_tick_ = 0;       // when the display was last asked whether it is in HDR mode
    bool display_hdr_ = true;

    std::wstring dump_dir_;
    bool dump_requested_ = false;
    std::atomic<long> dumps_{0};
    std::wstring auto_dump_dir_;
    int auto_dump_frame_ = -1;
};
