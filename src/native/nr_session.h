// Drives the DLSS 5 pass for one process, independent of how the frames are reached: the caller hands over
// the swap chain, device and queue of every presented frame, the session owns the engine and the D3D12 bridge.
// Used by the ReShade add-on (addon.cpp).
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

#include "d3d12_bridge.h"
#include "vdlss.h"

enum NrView { NR_VIEW_RESULT = 0, NR_VIEW_ORIGINAL = 1, NR_VIEW_SPLIT = 2 };

struct NrSettings {
    bool enabled = true;
    int view = NR_VIEW_RESULT;
    float intensity = 1.0f;         // 0..1: blend between the game's picture and the network's
    float tone = 1.0f;              // 0..1: local tone strength
    float structure = 1.0f;         // 0..1: local structure strength
    int style = 0;                  // 0 standard, 1 natural, 2 cinematic
    int width = 0, height = 0;      // processing resolution; 0: the largest one that fits
    int max_height = 1080;          // upper bound of the automatic choice
    int reuse = 0;                  // frames that apply the last delta again after each network pass
    int temporal = VD_TEMPORAL_ZERO;
    bool fixed_noise = false;       // testing: the same noise pattern every frame
};

enum NrState {
    NR_IDLE = 0,            // no D3D12 swap chain seen yet
    NR_LOADING,             // the model pack is being loaded
    NR_ENGINE_FAILED,       // message says why; retry() starts over
    NR_WAITING,             // engine ready, no frame presented yet
    NR_WRONG_ADAPTER,       // the game renders on another GPU than the network runs on
    NR_UNSUPPORTED,         // HDR output or a back buffer format the bridge cannot process
    NR_BRIDGE_FAILED,       // message says why; retry() attaches again
    NR_STANDBY,             // set_standby(): something else processes this game
    NR_ACTIVE,
};

struct NrStatus {
    NrState state = NR_IDLE;
    std::string message;            // the reason of a failure or of the standby, or empty
    std::string device;             // name of the CUDA device
    unsigned back_width = 0, back_height = 0;
    int back_format = 0;            // DXGI_FORMAT
    bool hdr = false;               // as told to on_present
    int work_width = 0, work_height = 0;
    double gpu_ms = 0.0;            // device time of the last network pass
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

    // Before the frame is presented, with the back buffer in the PRESENT state. `hdr`: the swap chain's colour
    // space is not sRGB.
    void on_present(IDXGISwapChain3* swapchain, ID3D12Device* device, ID3D12CommandQueue* queue, bool hdr);
    // Before the swap chain's buffers are released (resize) or the swap chain itself goes away.
    void on_swapchain_release(IDXGISwapChain3* swapchain, bool resize);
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
    void apply_params();
    void fail_locked(NrState state, const std::string& message);
    void detach_locked();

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
    int applied_style_ = -1;
    NrStatus status_;
    bool standby_ = false;
    std::string standby_reason_;
    D3D12Bridge bridge_;
    bool attached_ = false;                     // the bridge was set up for `active_` and has not failed since
    IDXGISwapChain3* active_ = nullptr;         // identity only, never dereferenced
    unsigned active_width_ = 0, active_height_ = 0;
    unsigned long long active_tick_ = 0;
    unsigned long long presents_ = 0;
    unsigned long long fps_tick_ = 0, fps_presents_ = 0;

    std::wstring dump_dir_;
    bool dump_requested_ = false;
    std::atomic<long> dumps_{0};
    std::wstring auto_dump_dir_;
    int auto_dump_frame_ = -1;
};
