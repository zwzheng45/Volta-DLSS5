// In-process D3D12 hook for Volta DLSS 5 (voltanr_hook.dll).
//
// Loaded into the target game process by dlss5.exe (via XXMI-style SetWindowsHookExW WH_CBT / WH_GETMESSAGE or
// CreateRemoteThread LoadLibraryW) or directly via an external injector (e.g. XXMI-Launcher Extra Libraries).
//
// Design highlights:
//   - Zero static imports on d3d12.dll, dxgi.dll or nvcuda.dll so transient global WH_CBT attachment in
//     unrelated desktop processes never loads graphics/CUDA runtimes and performs zero work.
//   - Pure COM VTable patching on real dxgi.dll / D3D12Core.dll objects (sits cleanly beneath sl.interposer.dll
//     and works with D3D12 Agility SDK, without .text patching or RWX trampolines).
//   - 3-tier ID3D12CommandQueue resolution: CreateSwapChain* (exact) -> ResizeBuffers1 (exact) -> ExecuteCommandLists
//     fallback for late-attached games.
//   - Background VdEngine loading so the game's render thread never stalls while uploading the 220 MiB pack.
//   - Hotkeys (Ctrl+Alt+..., only while the game window is foreground):
//       F10 on/off, F11 split-screen compare, F8 next processing resolution, F7 stats OSD, F6 diagnostic dump,
//       F5 cycle delta-reuse cadence (0/1/2).
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIDL_EXPLICIT_AGGREGATE_RETURNS
#define WIDL_EXPLICIT_AGGREGATE_RETURNS
#endif

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <string>

#include "d3d12_bridge.h"
#include "hook_ipc.h"
#include "vdlss.h"

// Exported hook procedures for SetWindowsHookExW (WH_CBT and WH_GETMESSAGE).
extern "C" __declspec(dllexport) LRESULT CALLBACK VoltaCBTProc(int code, WPARAM wparam, LPARAM lparam)
{
    return CallNextHookEx(nullptr, code, wparam, lparam);
}

extern "C" __declspec(dllexport) LRESULT CALLBACK VoltaGetMsgProc(int code, WPARAM wparam, LPARAM lparam)
{
    return CallNextHookEx(nullptr, code, wparam, lparam);
}

namespace {

// ---------------------------------------------------------------------------------------------------- globals

HANDLE g_map_handle = nullptr;
hook_ipc::HookSharedState* g_shared = nullptr;
hook_ipc::HookSharedState g_cfg{};
wchar_t g_exe_name[64] = {};
wchar_t g_dll_dir[MAX_PATH] = {};

LONG g_started = 0;
HANDLE g_init_thread = nullptr;
std::atomic<bool> g_stopping{false};

// Logging
SRWLOCK g_log_lock = SRWLOCK_INIT;
FILE* g_log_file = nullptr;
ULONGLONG g_start_tick = 0;

// Engine & Bridge
VdEngine* g_engine = nullptr;
char g_engine_luid[8] = {};
std::atomic<bool> g_engine_ready{false};

SRWLOCK g_bridge_lock = SRWLOCK_INIT;
D3D12Bridge g_bridge;
IUnknown* g_active_sc = nullptr;
UINT g_active_w = 0, g_active_h = 0;
ULONGLONG g_last_active_tick = 0;
bool g_wrong_adapter_logged = false;

// Runtime toggleable state (guarded by g_bridge_lock)
bool g_enabled = true;
bool g_split = false;
bool g_stats = false;
int g_reuse = 0;
int g_style_idx = 0;
unsigned long long g_present_frames = 0;
bool g_auto_dumped = false;
bool g_manual_dump_requested = false;
long g_manual_dumps = 0;
ULONGLONG g_osd_until_tick = 0;
std::wstring g_osd_banner;
ULONGLONG g_stats_start_tick = 0;
unsigned long long g_stats_start_frames = 0;
ULONGLONG g_stats_last_osd_tick = 0;
ULONGLONG g_stats_last_log_tick = 0;
double g_last_fps = 0.0;
int g_periodic_logs = 0;

// Re-entrancy guards
thread_local int g_present_depth = 0;
thread_local int g_resize_depth = 0;
thread_local int g_create_sc_depth = 0;

struct DepthGuard {
    int& depth;
    explicit DepthGuard(int& d) : depth(d) { ++depth; }
    ~DepthGuard() { --depth; }
};

// ---------------------------------------------------------------------------------------------------- logging

void set_shared_status(LONG bits, const char* text = nullptr)
{
    if (!g_shared) return;
    if (text) hook_ipc::copy_cstr(g_shared->last_status, sizeof(g_shared->last_status), text);
    if (bits) InterlockedOr(&g_shared->status_flags, bits);
}

void log_line(const char* fmt, ...)
{
    char msg[512];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, args);
    va_end(args);

    const unsigned long long ms = GetTickCount64() - g_start_tick;
    AcquireSRWLockExclusive(&g_log_lock);
    if (g_log_file) {
        std::fprintf(g_log_file, "[%7llu.%03llu] %s\n", ms / 1000, ms % 1000, msg);
        std::fflush(g_log_file);
    }
    ReleaseSRWLockExclusive(&g_log_lock);

    char dbg[600];
    std::snprintf(dbg, sizeof(dbg), "[VoltaNR] %s\n", msg);
    OutputDebugStringA(dbg);
}

void bridge_log_cb(const char* msg)
{
    log_line("bridge: %s", msg);
    if (g_bridge.failed()) set_shared_status(hook_ipc::kStatusFailed, msg);
}

bool file_exists(const wchar_t* path)
{
    if (!path || !path[0]) return false;
    const DWORD attr = GetFileAttributesW(path);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

void init_dll_dir(HMODULE mod)
{
    wchar_t full[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameW(mod, full, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        wchar_t* slash = wcsrchr(full, L'\\');
        if (!slash) slash = wcsrchr(full, L'/');
        if (slash) *slash = L'\0';
        hook_ipc::copy_wstr(g_dll_dir, MAX_PATH, full);
    } else {
        hook_ipc::copy_wstr(g_dll_dir, MAX_PATH, L".");
    }
}

void open_log_file()
{
    if (!g_cfg.log_path[0]) {
        std::swprintf(g_cfg.log_path, MAX_PATH, L"%ls\\voltanr_hook.log", g_dll_dir);
    }
    AcquireSRWLockExclusive(&g_log_lock);
    if (!g_log_file) {
        g_log_file = _wfopen(g_cfg.log_path, L"wb");
    }
    ReleaseSRWLockExclusive(&g_log_lock);
}

// --------------------------------------------------------------------------------------- standalone config

bool is_default_target(const wchar_t* exe_name)
{
    static const wchar_t* kDefaults[] = {
        L"HTGame.exe",
        L"HT-Win64-Shipping.exe",
        L"SilverPalaceClient-Win64-Shipping.exe",
        L"fakegame12.exe",
    };
    for (const wchar_t* name : kDefaults)
        if (_wcsicmp(name, exe_name) == 0) return true;
    return false;
}

void init_default_config(hook_ipc::HookSharedState& cfg)
{
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.magic = hook_ipc::kMagic;
    cfg.version = hook_ipc::kVersion;
    cfg.max_height = 1080;
    cfg.temporal = VD_TEMPORAL_ZERO;
    cfg.intensity = 1.0f;
    cfg.style = 0.0f;
    cfg.tone = 1.0f;
    cfg.structure = 1.0f;
    cfg.sched = VD_SCHED_BLOCKING;
    cfg.reuse = 0;
    cfg.start_enabled = 1;
    cfg.dump_frame = -1;
}

void apply_standalone_ini_if_present(hook_ipc::HookSharedState& cfg)
{
    wchar_t ini[MAX_PATH] = {};
    std::swprintf(ini, MAX_PATH, L"%ls\\voltanr_hook.ini", g_dll_dir);
    if (!file_exists(ini)) return;

    wchar_t buf[MAX_PATH] = {};
    if (GetPrivateProfileStringW(L"VoltaNR", L"pack", L"", buf, MAX_PATH, ini) > 0)
        hook_ipc::copy_wstr(cfg.pack_path, MAX_PATH, buf);
    if (GetPrivateProfileStringW(L"VoltaNR", L"log", L"", buf, MAX_PATH, ini) > 0)
        hook_ipc::copy_wstr(cfg.log_path, MAX_PATH, buf);
    if (GetPrivateProfileStringW(L"VoltaNR", L"dump", L"", buf, MAX_PATH, ini) > 0)
        hook_ipc::copy_wstr(cfg.dump_dir, MAX_PATH, buf);
    cfg.width = int(GetPrivateProfileIntW(L"VoltaNR", L"width", cfg.width, ini));
    cfg.height = int(GetPrivateProfileIntW(L"VoltaNR", L"height", cfg.height, ini));
    cfg.max_height = int(GetPrivateProfileIntW(L"VoltaNR", L"max_height", cfg.max_height, ini));
    cfg.reuse = int(GetPrivateProfileIntW(L"VoltaNR", L"reuse", cfg.reuse, ini));
    cfg.start_enabled = int(GetPrivateProfileIntW(L"VoltaNR", L"enabled", cfg.start_enabled, ini));
    cfg.split = int(GetPrivateProfileIntW(L"VoltaNR", L"split", cfg.split, ini));
    cfg.stats = int(GetPrivateProfileIntW(L"VoltaNR", L"stats", cfg.stats, ini));
    cfg.init_delay_ms = int(GetPrivateProfileIntW(L"VoltaNR", L"init_delay_ms", cfg.init_delay_ms, ini));
    if (GetPrivateProfileStringW(L"VoltaNR", L"intensity", L"", buf, MAX_PATH, ini) > 0)
        cfg.intensity = float(_wtof(buf));
    if (GetPrivateProfileStringW(L"VoltaNR", L"temporal", L"", buf, MAX_PATH, ini) > 0)
        cfg.temporal = _wcsicmp(buf, L"off") == 0 ? VD_TEMPORAL_OFF : VD_TEMPORAL_ZERO;
    cfg.hdr10 = int(GetPrivateProfileIntW(L"VoltaNR", L"hdr10", cfg.hdr10, ini));
    if (GetPrivateProfileStringW(L"VoltaNR", L"hdr_white", L"", buf, MAX_PATH, ini) > 0)
        cfg.white_nits = float(_wtof(buf));
}

void resolve_default_paths(hook_ipc::HookSharedState& cfg)
{
    if (!cfg.pack_path[0]) {
        wchar_t candidate[MAX_PATH] = {};
        std::swprintf(candidate, MAX_PATH, L"%ls\\vdlss_small.pack", g_dll_dir);
        if (!file_exists(candidate))
            std::swprintf(candidate, MAX_PATH, L"%ls\\..\\packs\\vdlss_small.pack", g_dll_dir);
        hook_ipc::copy_wstr(cfg.pack_path, MAX_PATH, candidate);
    }
    if (!cfg.log_path[0]) {
        std::swprintf(cfg.log_path, MAX_PATH, L"%ls\\voltanr_hook.log", g_dll_dir);
    }
    if (!cfg.dump_dir[0]) {
        std::swprintf(cfg.dump_dir, MAX_PATH, L"%ls\\dump12_hook", g_dll_dir);
    }
}

// --------------------------------------------------------------------------------------- COM & VTable helpers

IUnknown* com_identity(IUnknown* obj)
{
    if (!obj) return nullptr;
    IUnknown* id = nullptr;
    if (FAILED(obj->QueryInterface(__uuidof(IUnknown), reinterpret_cast<void**>(&id))) || !id) return obj;
    id->Release();
    return id;
}

struct VtableHook {
    void** slot = nullptr;
    void* original = nullptr;
    void* replacement = nullptr;

    bool install(void** vtable, int index, void* fn)
    {
        if (!vtable || !fn) return false;
        void** target = &vtable[index];
        if (*target == fn) return true;
        DWORD old_prot = 0;
        if (!VirtualProtect(target, sizeof(void*), PAGE_READWRITE, &old_prot)) return false;
        void* prev = InterlockedExchangePointer(target, fn);
        DWORD dummy = 0;
        VirtualProtect(target, sizeof(void*), old_prot, &dummy);
        slot = target;
        original = prev;
        replacement = fn;
        return true;
    }

    void uninstall()
    {
        if (!slot || !original) return;
        DWORD old_prot = 0;
        if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old_prot)) {
            InterlockedCompareExchangePointer(slot, original, replacement);
            DWORD dummy = 0;
            VirtualProtect(slot, sizeof(void*), old_prot, &dummy);
        }
        slot = nullptr;
        original = nullptr;
        replacement = nullptr;
    }
};

// --------------------------------------------------------------------------------------- Queue tracking

// Tier 1 & 2: exact swapchain -> ID3D12CommandQueue* map (from CreateSwapChain* and ResizeBuffers1).
struct SwapchainQueueEntry {
    IUnknown* sc_id = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    ULONGLONG tick = 0;
};

// Tier 3: fallback DIRECT command queues observed via ExecuteCommandLists (for late-attached games).
struct ObservedQueueEntry {
    ID3D12CommandQueue* queue = nullptr;
    IUnknown* device_id = nullptr;
    bool is_direct = false;
    DWORD last_tid = 0;
    ULONGLONG last_tick = 0;
};

// The colour space a game declared for a swap chain (IDXGISwapChain3::SetColorSpace1). DXGI has no way to ask.
struct SwapchainSpaceEntry {
    IUnknown* sc_id = nullptr;
    DXGI_COLOR_SPACE_TYPE space = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
};

constexpr int kMaxMapEntries = 32;
SRWLOCK g_queue_lock = SRWLOCK_INIT;
SwapchainQueueEntry g_sc_queues[kMaxMapEntries] = {};
SwapchainSpaceEntry g_sc_spaces[kMaxMapEntries] = {};
int g_sc_space_next = 0;

// declared == false: the swap chain is new (whatever was at its address before is forgotten).
void record_swapchain_space(IUnknown* sc_obj, DXGI_COLOR_SPACE_TYPE space, bool declared)
{
    if (!sc_obj) return;
    IUnknown* sc_id = com_identity(sc_obj);
    AcquireSRWLockExclusive(&g_queue_lock);
    int slot = -1;
    for (int i = 0; i < kMaxMapEntries; ++i) {
        if (g_sc_spaces[i].sc_id == sc_id) {
            slot = i;
            break;
        }
        if (!g_sc_spaces[i].sc_id && slot < 0) slot = i;
    }
    if (!declared) {
        if (slot >= 0 && g_sc_spaces[slot].sc_id == sc_id) g_sc_spaces[slot] = {};
    } else {
        if (slot < 0) slot = g_sc_space_next++ % kMaxMapEntries;
        g_sc_spaces[slot] = {sc_id, space};
    }
    ReleaseSRWLockExclusive(&g_queue_lock);
}

// The transfer of a swap chain's frames: what the game declared, else left to the format (BRIDGE_TRANSFER_AUTO).
int transfer_for_swapchain(IUnknown* sc_id, DXGI_FORMAT format, bool assume_hdr10)
{
    bool declared = false;
    DXGI_COLOR_SPACE_TYPE space = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    AcquireSRWLockShared(&g_queue_lock);
    for (int i = 0; i < kMaxMapEntries; ++i) {
        if (g_sc_spaces[i].sc_id == sc_id) {
            declared = true;
            space = g_sc_spaces[i].space;
            break;
        }
    }
    ReleaseSRWLockShared(&g_queue_lock);
    if (declared) {
        if (space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) return VD_TRANSFER_PQ;
        if (space == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709) return VD_TRANSFER_SCRGB;
        if (space == DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709) return BRIDGE_TRANSFER_AUTO;
        return BRIDGE_TRANSFER_UNSUPPORTED;
    }
    if (assume_hdr10 && (format == DXGI_FORMAT_R10G10B10A2_UNORM || format == DXGI_FORMAT_R10G10B10A2_TYPELESS)) return VD_TRANSFER_PQ;
    return BRIDGE_TRANSFER_AUTO;
}
ObservedQueueEntry g_observed_queues[kMaxMapEntries] = {};
std::atomic<bool> g_need_queue{true};

void record_swapchain_queue(IUnknown* sc_obj, IUnknown* device_or_queue, const char* source)
{
    if (!sc_obj || !device_or_queue) return;
    ID3D12CommandQueue* queue = nullptr;
    if (FAILED(device_or_queue->QueryInterface(__uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue))) || !queue)
        return;  // D3D11 device or non-D3D12 swapchain

    IUnknown* sc_id = com_identity(sc_obj);
    const ULONGLONG now = GetTickCount64();
    if (std::strncmp(source, "CreateSwapChain", 15) == 0) record_swapchain_space(sc_obj, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, false);

    AcquireSRWLockExclusive(&g_queue_lock);
    int slot = -1;
    int oldest = 0;
    for (int i = 0; i < kMaxMapEntries; ++i) {
        if (g_sc_queues[i].sc_id == sc_id) {
            slot = i;
            break;
        }
        if (!g_sc_queues[i].sc_id && slot < 0) slot = i;
        if (g_sc_queues[i].tick < g_sc_queues[oldest].tick) oldest = i;
    }
    if (slot < 0) slot = oldest;
    g_sc_queues[slot] = {sc_id, queue, now};
    ReleaseSRWLockExclusive(&g_queue_lock);

    log_line("captured D3D12 command queue %p for swapchain %p via %s", static_cast<void*>(queue), static_cast<void*>(sc_id), source);
    queue->Release();
}

void observe_command_queue(ID3D12CommandQueue* queue)
{
    if (!queue) return;
    const DWORD tid = GetCurrentThreadId();
    const ULONGLONG now = GetTickCount64();

    // Fast path: check if already classified.
    AcquireSRWLockShared(&g_queue_lock);
    for (int i = 0; i < kMaxMapEntries; ++i) {
        if (g_observed_queues[i].queue == queue) {
            if (g_observed_queues[i].is_direct) {
                g_observed_queues[i].last_tid = tid;
                g_observed_queues[i].last_tick = now;
            }
            ReleaseSRWLockShared(&g_queue_lock);
            return;
        }
    }
    ReleaseSRWLockShared(&g_queue_lock);

    // Slow path (once per unique command queue): query type & device outside the lock.
    const D3D12_COMMAND_QUEUE_DESC desc = queue->GetDesc();
    const bool is_direct = desc.Type == D3D12_COMMAND_LIST_TYPE_DIRECT;
    IUnknown* dev_id = nullptr;
    if (is_direct) {
        ID3D12Device* dev = nullptr;
        if (SUCCEEDED(queue->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&dev))) && dev) {
            dev_id = com_identity(dev);
            dev->Release();
        }
    }

    AcquireSRWLockExclusive(&g_queue_lock);
    int slot = -1;
    int oldest = 0;
    for (int i = 0; i < kMaxMapEntries; ++i) {
        if (g_observed_queues[i].queue == queue) {
            slot = i;
            break;
        }
        if (!g_observed_queues[i].queue && slot < 0) slot = i;
        if (g_observed_queues[i].last_tick < g_observed_queues[oldest].last_tick) oldest = i;
    }
    if (slot < 0) slot = oldest;
    g_observed_queues[slot] = {queue, dev_id, is_direct, tid, now};
    ReleaseSRWLockExclusive(&g_queue_lock);

    if (is_direct) {
        log_line("observed DIRECT command queue %p (device %p) via ExecuteCommandLists", static_cast<void*>(queue), static_cast<void*>(dev_id));
    }
}

ID3D12CommandQueue* resolve_queue_for_swapchain(IUnknown* sc_id, IUnknown* device_id, const char** method_out)
{
    const DWORD tid = GetCurrentThreadId();
    const ULONGLONG now = GetTickCount64();

    AcquireSRWLockShared(&g_queue_lock);
    // Tier 1 / Tier 2: exact map from CreateSwapChain* or ResizeBuffers1.
    for (int i = 0; i < kMaxMapEntries; ++i) {
        if (g_sc_queues[i].sc_id == sc_id && g_sc_queues[i].queue) {
            ID3D12CommandQueue* q = g_sc_queues[i].queue;
            ReleaseSRWLockShared(&g_queue_lock);
            if (method_out) *method_out = "CreateSwapChain/ResizeBuffers1";
            return q;
        }
    }

    // Tier 3: fallback DIRECT queue on the same ID3D12Device observed via ExecuteCommandLists.
    ID3D12CommandQueue* best = nullptr;
    bool best_same_tid = false;
    ULONGLONG best_tick = 0;
    for (int i = 0; i < kMaxMapEntries; ++i) {
        const auto& e = g_observed_queues[i];
        if (!e.queue || !e.is_direct || e.device_id != device_id) continue;
        if (now - e.last_tick > 3000) continue;
        const bool same_tid = (e.last_tid == tid);
        if (!best || (same_tid && !best_same_tid) || (same_tid == best_same_tid && e.last_tick > best_tick)) {
            best = e.queue;
            best_same_tid = same_tid;
            best_tick = e.last_tick;
        }
    }
    ReleaseSRWLockShared(&g_queue_lock);

    if (best && method_out) *method_out = "ExecuteCommandLists fallback";
    return best;
}

// --------------------------------------------------------------------------------------- Hotkeys & OSD

struct KeyLatch {
    int vk;
    bool down;
};

KeyLatch g_hotkeys[] = {
    {VK_F10, false},  // 0: toggle enabled
    {VK_F11, false},  // 1: toggle split-screen
    {VK_F8, false},   // 2: cycle processing resolution
    {VK_F7, false},   // 3: toggle stats OSD
    {VK_F6, false},   // 4: diagnostic dump
    {VK_F5, false},   // 5: cycle reuse cadence (0/1/2)
    {VK_F4, false},   // 6: cycle DLSS 5 style (Standard / Natural / Cinematic)
};

bool is_game_foreground()
{
    const HWND fg = GetForegroundWindow();
    if (!fg) return false;
    DWORD pid = 0;
    GetWindowThreadProcessId(fg, &pid);
    return pid == GetCurrentProcessId();
}

void show_banner(const std::wstring& text, ULONGLONG duration_ms)
{
    g_osd_banner = text;
    g_osd_until_tick = GetTickCount64() + duration_ms;
    g_bridge.set_osd(text);
}

std::wstring format_stats_osd()
{
    wchar_t buf[192];
    if (g_reuse > 0) {
        if (g_last_fps > 0.0) {
            std::swprintf(buf, 192, L"DLSS 5  %dx%d  %.0f fps  %.1f ms  (1/%d)%ls",
                          g_bridge.work_width(), g_bridge.work_height(), g_last_fps, g_bridge.gpu_ms(),
                          g_reuse + 1, g_split ? L"  SPLIT" : L"");
        } else {
            std::swprintf(buf, 192, L"DLSS 5 ON  %dx%d  (1/%d)%ls",
                          g_bridge.work_width(), g_bridge.work_height(), g_reuse + 1, g_split ? L"  SPLIT" : L"");
        }
    } else {
        if (g_last_fps > 0.0) {
            std::swprintf(buf, 192, L"DLSS 5  %dx%d  %.0f fps  %.1f ms%ls",
                          g_bridge.work_width(), g_bridge.work_height(), g_last_fps, g_bridge.gpu_ms(),
                          g_split ? L"  SPLIT" : L"");
        } else {
            std::swprintf(buf, 192, L"DLSS 5 ON  %dx%d%ls",
                          g_bridge.work_width(), g_bridge.work_height(), g_split ? L"  SPLIT" : L"");
        }
    }
    return buf;
}

void poll_hotkeys()
{
    if (!is_game_foreground()) {
        for (auto& k : g_hotkeys) k.down = false;
        return;
    }
    const bool mods = (GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0 && (GetAsyncKeyState(VK_MENU) & 0x8000) != 0;
    for (size_t i = 0; i < sizeof(g_hotkeys) / sizeof(g_hotkeys[0]); ++i) {
        const bool pressed = mods && ((GetAsyncKeyState(g_hotkeys[i].vk) & 0x8000) != 0);
        const bool edge = pressed && !g_hotkeys[i].down;
        g_hotkeys[i].down = pressed;
        if (!edge) continue;

        switch (i) {
        case 0:  // Ctrl+Alt+F10: on/off
            g_enabled = !g_enabled;
            if (g_enabled) g_bridge.request_reset();
            log_line("hotkey: DLSS 5 %s", g_enabled ? "ON" : "OFF");
            show_banner(g_enabled ? format_stats_osd() : L"DLSS 5 OFF", g_enabled ? 3000 : 1500);
            break;
        case 1:  // Ctrl+Alt+F11: split-screen
            g_split = !g_split;
            log_line("hotkey: split-screen %s", g_split ? "ON" : "OFF");
            show_banner(g_split ? L"DLSS 5  Split Compare ON" : L"DLSS 5  Split Compare OFF", 2500);
            break;
        case 2:  // Ctrl+Alt+F8: cycle resolution
            if (!g_bridge.plans().empty()) {
                const int next = ((g_bridge.plan() >= 0 ? g_bridge.plan() : 0) + 1) % int(g_bridge.plans().size());
                g_bridge.set_plan_choice(next);
                const auto& p = g_bridge.plans()[size_t(next)];
                log_line("hotkey: processing resolution -> %dx%d", p.first, p.second);
                wchar_t msg[96];
                std::swprintf(msg, 96, L"DLSS 5  %dx%d", p.first, p.second);
                show_banner(msg, 3000);
            }
            break;
        case 3:  // Ctrl+Alt+F7: toggle stats OSD
            g_stats = !g_stats;
            log_line("hotkey: stats OSD %s", g_stats ? "ON" : "OFF");
            if (g_stats) {
                g_bridge.set_osd(format_stats_osd());
            } else {
                g_osd_until_tick = 0;
                g_bridge.set_osd(L"");
            }
            break;
        case 4:  // Ctrl+Alt+F6: diagnostic dump
            g_manual_dump_requested = true;
            log_line("hotkey: diagnostic dump requested");
            break;
        case 5:  // Ctrl+Alt+F5: cycle reuse cadence
            g_reuse = (g_reuse + 1) % 3;
            g_bridge.request_reset();
            log_line("hotkey: reuse cadence -> %d (network every %d frame(s))", g_reuse, g_reuse + 1);
            {
                wchar_t msg[96];
                if (g_reuse == 0) std::swprintf(msg, 96, L"DLSS 5  Every Frame (1/1)");
                else std::swprintf(msg, 96, L"DLSS 5  Reuse Cadence (1/%d)", g_reuse + 1);
                show_banner(msg, 2500);
            }
            break;
        case 6:  // Ctrl+Alt+F4: cycle style (Standard / Natural / Cinematic)
            g_style_idx = (g_style_idx + 1) % 3;
            if (g_engine) {
                vd_set_param(g_engine, "style", float(g_style_idx) / 128.0f);
                g_bridge.request_reset();
            }
            {
                static const wchar_t* kNames[] = {L"Standard", L"Natural", L"Cinematic"};
                log_line("hotkey: style -> %ls", kNames[g_style_idx]);
                wchar_t msg[96];
                std::swprintf(msg, 96, L"DLSS 5  Style: %ls", kNames[g_style_idx]);
                show_banner(msg, 2500);
            }
            break;
        }
    }
}

// --------------------------------------------------------------------------------------- Hook callbacks

using FnPresent = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using FnPresent1 = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
using FnResizeBuffers = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT);
using FnResizeBuffers1 = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain3*, UINT, UINT, UINT, DXGI_FORMAT, UINT, const UINT*, IUnknown* const*);
using FnCreateSwapChain = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**);
using FnCreateSwapChainForHwnd = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*,
                                                             const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);
using FnCreateSwapChainForCoreWindow = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory2*, IUnknown*, IUnknown*, const DXGI_SWAP_CHAIN_DESC1*,
                                                                   IDXGIOutput*, IDXGISwapChain1**);
using FnCreateSwapChainForComposition = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory2*, IUnknown*, const DXGI_SWAP_CHAIN_DESC1*,
                                                                    IDXGIOutput*, IDXGISwapChain1**);
using FnExecuteCommandLists = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
using FnSetColorSpace1 = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain3*, DXGI_COLOR_SPACE_TYPE);

VtableHook g_hk_present;
VtableHook g_hk_present1;
VtableHook g_hk_resize;
VtableHook g_hk_resize1;
VtableHook g_hk_color_space;
VtableHook g_hk_exec_lists;

// Support up to 2 distinct IDXGIFactory vtables (CreateDXGIFactory1 vs CreateDXGIFactory2 if they ever differ).
struct FactoryHookSet {
    void** vtable = nullptr;
    VtableHook create_sc;
    VtableHook create_sc_hwnd;
    VtableHook create_sc_core;
    VtableHook create_sc_comp;
};
FactoryHookSet g_factory_hooks[2] = {};
int g_factory_hook_count = 0;

template <int Idx>
HRESULT STDMETHODCALLTYPE hook_CreateSwapChain(IDXGIFactory* self, IUnknown* device, DXGI_SWAP_CHAIN_DESC* desc, IDXGISwapChain** sc)
{
    DepthGuard guard(g_create_sc_depth);
    auto orig = reinterpret_cast<FnCreateSwapChain>(g_factory_hooks[Idx].create_sc.original);
    const HRESULT hr = orig(self, device, desc, sc);
    if (g_create_sc_depth == 1 && SUCCEEDED(hr) && sc && *sc) {
        record_swapchain_queue(*sc, device, "CreateSwapChain");
    }
    return hr;
}

template <int Idx>
HRESULT STDMETHODCALLTYPE hook_CreateSwapChainForHwnd(IDXGIFactory2* self, IUnknown* device, HWND hwnd, const DXGI_SWAP_CHAIN_DESC1* desc,
                                                      const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fs_desc, IDXGIOutput* output, IDXGISwapChain1** sc)
{
    DepthGuard guard(g_create_sc_depth);
    auto orig = reinterpret_cast<FnCreateSwapChainForHwnd>(g_factory_hooks[Idx].create_sc_hwnd.original);
    const HRESULT hr = orig(self, device, hwnd, desc, fs_desc, output, sc);
    if (g_create_sc_depth == 1 && SUCCEEDED(hr) && sc && *sc) {
        record_swapchain_queue(*sc, device, "CreateSwapChainForHwnd");
    }
    return hr;
}

template <int Idx>
HRESULT STDMETHODCALLTYPE hook_CreateSwapChainForCoreWindow(IDXGIFactory2* self, IUnknown* device, IUnknown* window,
                                                            const DXGI_SWAP_CHAIN_DESC1* desc, IDXGIOutput* output, IDXGISwapChain1** sc)
{
    DepthGuard guard(g_create_sc_depth);
    auto orig = reinterpret_cast<FnCreateSwapChainForCoreWindow>(g_factory_hooks[Idx].create_sc_core.original);
    const HRESULT hr = orig(self, device, window, desc, output, sc);
    if (g_create_sc_depth == 1 && SUCCEEDED(hr) && sc && *sc) {
        record_swapchain_queue(*sc, device, "CreateSwapChainForCoreWindow");
    }
    return hr;
}

template <int Idx>
HRESULT STDMETHODCALLTYPE hook_CreateSwapChainForComposition(IDXGIFactory2* self, IUnknown* device, const DXGI_SWAP_CHAIN_DESC1* desc,
                                                             IDXGIOutput* output, IDXGISwapChain1** sc)
{
    DepthGuard guard(g_create_sc_depth);
    auto orig = reinterpret_cast<FnCreateSwapChainForComposition>(g_factory_hooks[Idx].create_sc_comp.original);
    const HRESULT hr = orig(self, device, desc, output, sc);
    if (g_create_sc_depth == 1 && SUCCEEDED(hr) && sc && *sc) {
        record_swapchain_queue(*sc, device, "CreateSwapChainForComposition");
    }
    return hr;
}

void STDMETHODCALLTYPE hook_ExecuteCommandLists(ID3D12CommandQueue* self, UINT count, ID3D12CommandList* const* lists)
{
    if (g_need_queue.load(std::memory_order_relaxed) && g_present_depth == 0) {
        observe_command_queue(self);
    }
    auto orig = reinterpret_cast<FnExecuteCommandLists>(g_hk_exec_lists.original);
    orig(self, count, lists);
}

void on_resize(IDXGISwapChain* sc, IUnknown* const* present_queues)
{
    if (!sc) return;
    IUnknown* sc_id = com_identity(sc);
    if (present_queues && present_queues[0]) {
        record_swapchain_queue(sc, present_queues[0], "ResizeBuffers1");
    }

    AcquireSRWLockExclusive(&g_bridge_lock);
    if (g_active_sc == sc_id && g_bridge.ready()) {
        log_line("ResizeBuffers on active swapchain %p: flushing bridge", static_cast<void*>(sc_id));
        g_bridge.flush();
    }
    ReleaseSRWLockExclusive(&g_bridge_lock);
}

HRESULT STDMETHODCALLTYPE hook_ResizeBuffers(IDXGISwapChain* self, UINT count, UINT width, UINT height, DXGI_FORMAT format, UINT flags)
{
    DepthGuard guard(g_resize_depth);
    if (g_resize_depth == 1) on_resize(self, nullptr);
    auto orig = reinterpret_cast<FnResizeBuffers>(g_hk_resize.original);
    return orig(self, count, width, height, format, flags);
}

HRESULT STDMETHODCALLTYPE hook_ResizeBuffers1(IDXGISwapChain3* self, UINT count, UINT width, UINT height, DXGI_FORMAT format, UINT flags,
                                              const UINT* node_mask, IUnknown* const* present_queues)
{
    DepthGuard guard(g_resize_depth);
    if (g_resize_depth == 1) on_resize(self, present_queues);
    auto orig = reinterpret_cast<FnResizeBuffers1>(g_hk_resize1.original);
    return orig(self, count, width, height, format, flags, node_mask, present_queues);
}

HRESULT STDMETHODCALLTYPE hook_SetColorSpace1(IDXGISwapChain3* self, DXGI_COLOR_SPACE_TYPE space)
{
    auto orig = reinterpret_cast<FnSetColorSpace1>(g_hk_color_space.original);
    const HRESULT hr = orig(self, space);
    if (SUCCEEDED(hr)) {
        record_swapchain_space(self, space, true);
        log_line("swapchain %p: colour space %d", static_cast<void*>(com_identity(self)), int(space));
    }
    return hr;
}

void on_present(IDXGISwapChain* sc, UINT flags)
{
    if (!sc || (flags & DXGI_PRESENT_TEST) != 0) return;
    if (g_stopping.load(std::memory_order_relaxed)) return;
    if (!g_engine_ready.load(std::memory_order_acquire) || !g_engine) return;

    ID3D12Device* dev = nullptr;
    if (FAILED(sc->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&dev))) || !dev) {
        return;  // D3D11 or other swapchain (e.g. embedded CEF3)
    }
    IDXGISwapChain3* sc3 = nullptr;
    if (FAILED(sc->QueryInterface(__uuidof(IDXGISwapChain3), reinterpret_cast<void**>(&sc3))) || !sc3) {
        dev->Release();
        return;
    }

    DXGI_SWAP_CHAIN_DESC1 desc1{};
    if (FAILED(sc3->GetDesc1(&desc1)) || desc1.Width < 320 || desc1.Height < 180) {
        sc3->Release();
        dev->Release();
        return;
    }

    // Check adapter LUID before taking ownership, so a secondary helper swapchain on AMD iGPU never disables DLSS 5.
    const LUID luid = dev->GetAdapterLuid();
    if (std::memcmp(&luid, g_engine_luid, 8) != 0) {
        if (!g_wrong_adapter_logged) {
            g_wrong_adapter_logged = true;
            log_line("ignoring swapchain %ux%u on non-CUDA adapter (LUID %08lx:%08lx); set this game to High Performance (%s) in Windows Graphics Settings",
                     desc1.Width, desc1.Height, static_cast<unsigned long>(luid.HighPart), static_cast<unsigned long>(luid.LowPart),
                     vd_device_name(g_engine));
        }
        sc3->Release();
        dev->Release();
        return;
    }

    IUnknown* sc_id = com_identity(sc);
    IUnknown* dev_id = com_identity(dev);
    const ULONGLONG now = GetTickCount64();

    AcquireSRWLockExclusive(&g_bridge_lock);

    // Adopt or switch active swapchain if needed.
    bool adopt = false;
    if (g_active_sc != sc_id) {
        const unsigned long long area_new = static_cast<unsigned long long>(desc1.Width) * desc1.Height;
        const unsigned long long area_cur = static_cast<unsigned long long>(g_active_w) * g_active_h;
        if (!g_active_sc || (now - g_last_active_tick > 2000) || (area_new > area_cur)) {
            adopt = true;
        } else {
            ReleaseSRWLockExclusive(&g_bridge_lock);
            sc3->Release();
            dev->Release();
            return;
        }
    }

    if (adopt) {
        g_need_queue.store(true, std::memory_order_relaxed);
        const char* method = nullptr;
        ID3D12CommandQueue* queue = resolve_queue_for_swapchain(sc_id, dev_id, &method);
        if (!queue) {
            // Late-attached process: ExecuteCommandLists will populate the queue on the next frame.
            ReleaseSRWLockExclusive(&g_bridge_lock);
            sc3->Release();
            dev->Release();
            return;
        }
        if (g_bridge.ready()) g_bridge.shutdown();
        if (!g_bridge.init(g_engine, dev, queue, &bridge_log_cb)) {
            g_active_sc = sc_id;
            g_active_w = desc1.Width;
            g_active_h = desc1.Height;
            g_last_active_tick = now;
            set_shared_status(hook_ipc::kStatusFailed, "D3D12Bridge::init failed");
            ReleaseSRWLockExclusive(&g_bridge_lock);
            sc3->Release();
            dev->Release();
            return;
        }

        g_bridge.set_max_height(g_cfg.max_height > 0 ? g_cfg.max_height : 1080);
        if (g_cfg.width > 0 && g_cfg.height > 0) {
            int choice = -1;
            for (size_t i = 0; i < g_bridge.plans().size(); ++i) {
                if (g_bridge.plans()[i].first == g_cfg.width && g_bridge.plans()[i].second == g_cfg.height) {
                    choice = int(i);
                    break;
                }
            }
            if (choice >= 0) {
                g_bridge.set_plan_choice(choice);
            } else {
                log_line("requested processing size %dx%d not in pack; falling back to automatic", g_cfg.width, g_cfg.height);
            }
        }

        g_active_sc = sc_id;
        g_active_w = desc1.Width;
        g_active_h = desc1.Height;
        g_last_active_tick = now;
        g_need_queue.store(false, std::memory_order_relaxed);
        g_stats_start_tick = now;
        g_stats_start_frames = 0;
        g_stats_last_osd_tick = now;
        g_stats_last_log_tick = now;
        g_last_fps = 0.0;
        g_present_frames = 0;
        log_line("attached to D3D12 swapchain %p (%ux%u, fmt %d) using queue %p (%s)",
                 static_cast<void*>(sc_id), desc1.Width, desc1.Height, int(desc1.Format), static_cast<void*>(queue), method);
        char status_msg[192];
        std::snprintf(status_msg, sizeof(status_msg), "active on %ux%u (fmt %d)", desc1.Width, desc1.Height, int(desc1.Format));
        set_shared_status(hook_ipc::kStatusBridgeActive, status_msg);
        if (g_enabled && g_cfg.dump_frame < 0) {
            show_banner(L"DLSS 5 ON", 3500);
        }
    }

    g_active_w = desc1.Width;
    g_active_h = desc1.Height;
    g_last_active_tick = now;

    if (!g_bridge.ready()) {
        ReleaseSRWLockExclusive(&g_bridge_lock);
        sc3->Release();
        dev->Release();
        return;
    }

    poll_hotkeys();

    const bool banner_active = g_osd_until_tick != 0 && now < g_osd_until_tick;
    if (!banner_active && g_osd_until_tick != 0) {
        g_osd_until_tick = 0;
        if (!g_stats) g_bridge.set_osd(L"");
    }

    if (g_enabled && g_stats && !banner_active && (now - g_stats_last_osd_tick >= 500)) {
        g_bridge.set_osd(format_stats_osd());
        g_stats_last_osd_tick = now;
    }

    // When disabled and no temporary banner is showing, skip D3D12Bridge completely (zero GPU cost).
    const bool run_bridge = g_enabled || banner_active;
    if (run_bridge) {
        BridgeFrameOptions opts{};
        opts.temporal = g_cfg.temporal;
        opts.split = g_split;
        opts.transfer = transfer_for_swapchain(sc_id, desc1.Format, g_cfg.hdr10 != 0);
        opts.white_nits = g_cfg.white_nits;
        if (!g_enabled) {
            opts.mode = VD_SHARED_BYPASS;
        } else if (g_reuse > 0 && (g_present_frames % static_cast<unsigned long long>(g_reuse + 1)) != 0) {
            opts.mode = VD_SHARED_REUSE;
        } else {
            opts.mode = VD_SHARED_FULL;
        }

        const UINT bb_index = sc3->GetCurrentBackBufferIndex();
        ID3D12Resource* backbuffer = nullptr;
        if (SUCCEEDED(sc3->GetBuffer(bb_index, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&backbuffer))) && backbuffer) {
            const bool processed = g_bridge.process(backbuffer, opts);
            backbuffer->Release();

            if (processed) {
                const unsigned long long bridge_idx = g_bridge.frames() - 1;
                if (g_cfg.dump_frame >= 0 && !g_auto_dumped && bridge_idx == static_cast<unsigned long long>(g_cfg.dump_frame)) {
                    g_auto_dumped = true;
                    if (g_bridge.dump(g_cfg.dump_dir)) {
                        log_line("auto diagnostic dump written to %ls (bridge frame %llu)", g_cfg.dump_dir, bridge_idx);
                    }
                }
                if (g_manual_dump_requested) {
                    g_manual_dump_requested = false;
                    CreateDirectoryW(g_cfg.dump_dir, nullptr);
                    wchar_t dir[MAX_PATH] = {};
                    std::swprintf(dir, MAX_PATH, L"%ls\\frame%03ld", g_cfg.dump_dir, g_manual_dumps++);
                    if (g_bridge.dump(dir)) {
                        log_line("manual diagnostic dump written to %ls", dir);
                        wchar_t msg[96];
                        std::swprintf(msg, 96, L"DLSS 5  Dumped frame%03ld", g_manual_dumps - 1);
                        show_banner(msg, 2500);
                    }
                }
                if (g_bridge.frames() == 1 && g_enabled && g_cfg.dump_frame < 0) {
                    // Refresh initial banner with resolved processing dimensions.
                    show_banner(format_stats_osd(), 3500);
                }
            }
        }
    }

    g_present_frames++;
    const ULONGLONG dt = now - g_stats_start_tick;
    if (dt >= 2000) {
        const unsigned long long df = g_present_frames - g_stats_start_frames;
        g_last_fps = double(df) * 1000.0 / double(dt);
        g_stats_start_tick = now;
        g_stats_start_frames = g_present_frames;
        if (g_enabled && g_bridge.work_width() > 0 && (g_periodic_logs < 5 || (now - g_stats_last_log_tick >= 15000))) {
            g_periodic_logs++;
            g_stats_last_log_tick = now;
            log_line("perf: %.1f fps | backbuffer %ux%u -> work %dx%d | network %.2f ms | reuse 1/%d",
                     g_last_fps, desc1.Width, desc1.Height, g_bridge.work_width(), g_bridge.work_height(),
                     g_bridge.gpu_ms(), g_reuse + 1);
        }
    }

    ReleaseSRWLockExclusive(&g_bridge_lock);
    sc3->Release();
    dev->Release();
}

HRESULT STDMETHODCALLTYPE hook_Present(IDXGISwapChain* self, UINT sync_interval, UINT flags)
{
    DepthGuard guard(g_present_depth);
    if (g_present_depth == 1) on_present(self, flags);
    auto orig = reinterpret_cast<FnPresent>(g_hk_present.original);
    return orig(self, sync_interval, flags);
}

HRESULT STDMETHODCALLTYPE hook_Present1(IDXGISwapChain1* self, UINT sync_interval, UINT flags, const DXGI_PRESENT_PARAMETERS* params)
{
    DepthGuard guard(g_present_depth);
    if (g_present_depth == 1) on_present(self, flags);
    auto orig = reinterpret_cast<FnPresent1>(g_hk_present1.original);
    return orig(self, sync_interval, flags, params);
}

// --------------------------------------------------------------------------------------- VTable installation

bool install_factory_hooks_for(void** vtable)
{
    if (!vtable) return false;
    for (int i = 0; i < g_factory_hook_count; ++i) {
        if (g_factory_hooks[i].vtable == vtable) return true;  // already hooked
    }
    if (g_factory_hook_count >= 2) return false;
    const int idx = g_factory_hook_count++;
    auto& set = g_factory_hooks[idx];
    set.vtable = vtable;
    if (idx == 0) {
        set.create_sc.install(vtable, 10, reinterpret_cast<void*>(&hook_CreateSwapChain<0>));
        set.create_sc_hwnd.install(vtable, 15, reinterpret_cast<void*>(&hook_CreateSwapChainForHwnd<0>));
        set.create_sc_core.install(vtable, 16, reinterpret_cast<void*>(&hook_CreateSwapChainForCoreWindow<0>));
        set.create_sc_comp.install(vtable, 24, reinterpret_cast<void*>(&hook_CreateSwapChainForComposition<0>));
    } else {
        set.create_sc.install(vtable, 10, reinterpret_cast<void*>(&hook_CreateSwapChain<1>));
        set.create_sc_hwnd.install(vtable, 15, reinterpret_cast<void*>(&hook_CreateSwapChainForHwnd<1>));
        set.create_sc_core.install(vtable, 16, reinterpret_cast<void*>(&hook_CreateSwapChainForCoreWindow<1>));
        set.create_sc_comp.install(vtable, 24, reinterpret_cast<void*>(&hook_CreateSwapChainForComposition<1>));
    }
    return true;
}

bool install_d3d12_hooks()
{
    // Wait until the game itself has loaded both dxgi.dll and d3d12.dll so we never race Agility SDK / unpackers.
    HMODULE h_dxgi = nullptr;
    HMODULE h_d3d12 = nullptr;
    const ULONGLONG wait_start = GetTickCount64();
    ULONGLONG last_wait_log = wait_start;
    while (!g_stopping.load(std::memory_order_relaxed)) {
        h_dxgi = GetModuleHandleW(L"dxgi.dll");
        h_d3d12 = GetModuleHandleW(L"d3d12.dll");
        if (h_dxgi && h_d3d12) break;
        const ULONGLONG elapsed = GetTickCount64() - wait_start;
        if (elapsed >= 60000) {
            log_line("timed out waiting 60s for dxgi.dll (%p) and d3d12.dll (%p) — is the game using D3D12?",
                     static_cast<void*>(h_dxgi), static_cast<void*>(h_d3d12));
            return false;
        }
        if (GetTickCount64() - last_wait_log >= 5000) {
            last_wait_log = GetTickCount64();
            log_line("waiting for game to load dxgi.dll (%p) & d3d12.dll (%p)...",
                     static_cast<void*>(h_dxgi), static_cast<void*>(h_d3d12));
        }
        Sleep(5);
    }
    if (g_stopping.load(std::memory_order_relaxed)) return false;

    using FnCreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID, void**);
    using FnCreateDXGIFactory2 = HRESULT(WINAPI*)(UINT, REFIID, void**);
    using FnD3D12CreateDevice = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);

    auto pCreateDXGIFactory1 = reinterpret_cast<FnCreateDXGIFactory1>(reinterpret_cast<void*>(GetProcAddress(h_dxgi, "CreateDXGIFactory1")));
    auto pCreateDXGIFactory2 = reinterpret_cast<FnCreateDXGIFactory2>(reinterpret_cast<void*>(GetProcAddress(h_dxgi, "CreateDXGIFactory2")));
    auto pD3D12CreateDevice = reinterpret_cast<FnD3D12CreateDevice>(reinterpret_cast<void*>(GetProcAddress(h_d3d12, "D3D12CreateDevice")));
    if ((!pCreateDXGIFactory1 && !pCreateDXGIFactory2) || !pD3D12CreateDevice) {
        log_line("missing DXGI/D3D12 entry points (f1=%p f2=%p d12=%p)",
                 reinterpret_cast<void*>(pCreateDXGIFactory1), reinterpret_cast<void*>(pCreateDXGIFactory2),
                 reinterpret_cast<void*>(pD3D12CreateDevice));
        return false;
    }

    IDXGIFactory4* factory = nullptr;
    HRESULT hr = pCreateDXGIFactory1
                     ? pCreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))
                     : pCreateDXGIFactory2(0, __uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory));
    if (FAILED(hr) || !factory) {
        log_line("dummy CreateDXGIFactory failed: 0x%08lx", static_cast<unsigned long>(hr));
        return false;
    }

    void** factory1_vtbl = *reinterpret_cast<void***>(factory);
    void** factory2_vtbl = nullptr;
    if (pCreateDXGIFactory2) {
        IDXGIFactory4* f2 = nullptr;
        if (SUCCEEDED(pCreateDXGIFactory2(0, __uuidof(IDXGIFactory4), reinterpret_cast<void**>(&f2))) && f2) {
            factory2_vtbl = *reinterpret_cast<void***>(f2);
            f2->Release();
        }
    }

    // Prefer NVIDIA adapter for the dummy device so D3D12Core.dll matches the game's hardware path.
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* cand = nullptr;
        if (factory->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 ad{};
        cand->GetDesc1(&ad);
        if (ad.VendorId == 0x10DE && !(ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && !adapter) {
            adapter = cand;
        } else {
            cand->Release();
        }
    }

    ID3D12Device* dev = nullptr;
    hr = pD3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&dev));
    if (FAILED(hr) && adapter) {
        hr = pD3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&dev));
    }
    if (adapter) adapter->Release();
    if (FAILED(hr) || !dev) {
        log_line("dummy D3D12CreateDevice failed: 0x%08lx", static_cast<unsigned long>(hr));
        factory->Release();
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qdesc{};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* queue = nullptr;
    hr = dev->CreateCommandQueue(&qdesc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue));
    if (FAILED(hr) || !queue) {
        log_line("dummy CreateCommandQueue failed: 0x%08lx", static_cast<unsigned long>(hr));
        dev->Release();
        factory->Release();
        return false;
    }

    HWND dummy_hwnd = CreateWindowExW(0, L"STATIC", L"VoltaNRDummy", WS_OVERLAPPEDWINDOW, 0, 0, 64, 64,
                                      nullptr, nullptr, nullptr, nullptr);
    if (!dummy_hwnd) {
        log_line("dummy CreateWindowExW failed: %lu", GetLastError());
        queue->Release();
        dev->Release();
        factory->Release();
        return false;
    }

    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = 64;
    sd.Height = 64;
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

    IDXGISwapChain1* sc1 = nullptr;
    IDXGISwapChain3* sc3 = nullptr;
    hr = factory->CreateSwapChainForHwnd(queue, dummy_hwnd, &sd, nullptr, nullptr, &sc1);
    if (SUCCEEDED(hr) && sc1) {
        hr = sc1->QueryInterface(__uuidof(IDXGISwapChain3), reinterpret_cast<void**>(&sc3));
    }
    if (FAILED(hr) || !sc3) {
        log_line("dummy CreateSwapChainForHwnd/QI3 failed: 0x%08lx", static_cast<unsigned long>(hr));
        if (sc1) sc1->Release();
        DestroyWindow(dummy_hwnd);
        queue->Release();
        dev->Release();
        factory->Release();
        return false;
    }

    void** sc_vtbl = *reinterpret_cast<void***>(sc3);
    void** queue_vtbl = *reinterpret_cast<void***>(queue);

    // Pin dxgi.dll and D3D12Core.dll so their vtables remain resident for the lifetime of the game process.
    HMODULE pinned = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, L"dxgi.dll", &pinned);
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, L"D3D12Core.dll", &pinned);

    // Release all dummy objects BEFORE installing vtable patches so teardown never enters our hooks.
    sc3->Release();
    sc1->Release();
    DestroyWindow(dummy_hwnd);
    queue->Release();
    dev->Release();
    factory->Release();

    install_factory_hooks_for(factory1_vtbl);
    if (factory2_vtbl && factory2_vtbl != factory1_vtbl) install_factory_hooks_for(factory2_vtbl);

    const bool ok_p = g_hk_present.install(sc_vtbl, 8, reinterpret_cast<void*>(&hook_Present));
    const bool ok_r = g_hk_resize.install(sc_vtbl, 13, reinterpret_cast<void*>(&hook_ResizeBuffers));
    const bool ok_p1 = g_hk_present1.install(sc_vtbl, 22, reinterpret_cast<void*>(&hook_Present1));
    const bool ok_r1 = g_hk_resize1.install(sc_vtbl, 39, reinterpret_cast<void*>(&hook_ResizeBuffers1));
    const bool ok_q = g_hk_exec_lists.install(queue_vtbl, 10, reinterpret_cast<void*>(&hook_ExecuteCommandLists));
    const bool ok_c = g_hk_color_space.install(sc_vtbl, 38, reinterpret_cast<void*>(&hook_SetColorSpace1));     // HDR only: not required

    log_line("vtable hooks installed: factory=%d (vtable=%p) swapchain=(P:%d P1:%d R:%d R1:%d C:%d vtable=%p) queue=(ECL:%d vtable=%p)",
             g_factory_hook_count, static_cast<void*>(factory1_vtbl), int(ok_p), int(ok_p1), int(ok_r), int(ok_r1), int(ok_c),
             static_cast<void*>(sc_vtbl), int(ok_q), static_cast<void*>(queue_vtbl));
    return ok_p && ok_p1 && ok_r && ok_r1 && ok_q;
}

// --------------------------------------------------------------------------------------- Init thread

DWORD WINAPI hook_init_thread(LPVOID)
{
    // If loaded without dlss5.exe shared memory, load optional standalone INI overrides.
    if (!g_shared) {
        apply_standalone_ini_if_present(g_cfg);
    }
    resolve_default_paths(g_cfg);
    open_log_file();

    g_enabled = g_cfg.start_enabled != 0;
    g_split = g_cfg.split != 0;
    g_stats = g_cfg.stats != 0;
    g_reuse = std::max(0, g_cfg.reuse);

    log_line("attached to %ls (PID %lu), dll dir %ls, pack %ls",
             g_exe_name, GetCurrentProcessId(), g_dll_dir, g_cfg.pack_path);
    log_line("options: enabled=%d split=%d stats=%d reuse=%d max_height=%d size=%dx%d temporal=%d intensity=%.2f delay=%dms dump_frame=%d "
             "hdr10=%d hdr_white=%.0f",
             int(g_enabled), int(g_split), int(g_stats), g_reuse, g_cfg.max_height, g_cfg.width, g_cfg.height,
             g_cfg.temporal, double(g_cfg.intensity), g_cfg.init_delay_ms, g_cfg.dump_frame, g_cfg.hdr10, double(g_cfg.white_nits));

    if (g_cfg.init_delay_ms > 0) {
        log_line("sleeping init_delay_ms = %d ms", g_cfg.init_delay_ms);
        Sleep(DWORD(g_cfg.init_delay_ms));
    }

    // Step 1: Install D3D12/DXGI vtable hooks FIRST so we catch CreateSwapChainForHwnd as early as possible.
    if (!install_d3d12_hooks()) {
        set_shared_status(hook_ipc::kStatusFailed, "failed to install D3D12/DXGI vtable hooks");
        return 1;
    }
    set_shared_status(hook_ipc::kStatusHooksInstalled, "D3D12/DXGI hooks installed");

    // Step 2: Load the Volta DLSS 5 model pack in the background (render thread stays unstalled while loading).
    const ULONGLONG t0 = GetTickCount64();
    VdEngine* engine = nullptr;
    if (vd_create(g_cfg.pack_path, -1, g_cfg.sched, &engine)) {
        log_line("vd_create failed (%ls): %s", g_cfg.pack_path, vd_last_error());
        set_shared_status(hook_ipc::kStatusFailed, vd_last_error());
        return 1;
    }
    vd_set_param(engine, "intensity", g_cfg.intensity);
    vd_set_param(engine, "style", g_cfg.style);
    vd_set_param(engine, "tone", g_cfg.tone);
    vd_set_param(engine, "structure", g_cfg.structure);
    vd_set_param(engine, "fixed_noise", g_cfg.fixed_noise ? 1.0f : 0.0f);
    if (g_cfg.style > 0.011f) g_style_idx = 2;
    else if (g_cfg.style > 0.003f) g_style_idx = 1;
    else g_style_idx = 0;
    vd_device_luid(engine, g_engine_luid);

    g_engine = engine;
    g_engine_ready.store(true, std::memory_order_release);

    const ULONGLONG load_ms = GetTickCount64() - t0;
    log_line("engine ready on %s in %llu ms (%d plans)", vd_device_name(engine), load_ms, vd_plan_count(engine));
    char status_msg[192];
    std::snprintf(status_msg, sizeof(status_msg), "engine ready on %s (%llu ms)", vd_device_name(engine), load_ms);
    set_shared_status(hook_ipc::kStatusEngineReady, status_msg);
    return 0;
}

void cleanup_explicit_unload()
{
    g_stopping.store(true, std::memory_order_release);
    if (g_init_thread) {
        WaitForSingleObject(g_init_thread, 3000);
        CloseHandle(g_init_thread);
        g_init_thread = nullptr;
    }
    g_hk_present.uninstall();
    g_hk_present1.uninstall();
    g_hk_resize.uninstall();
    g_hk_resize1.uninstall();
    g_hk_color_space.uninstall();
    g_hk_exec_lists.uninstall();
    for (int i = 0; i < g_factory_hook_count; ++i) {
        g_factory_hooks[i].create_sc.uninstall();
        g_factory_hooks[i].create_sc_hwnd.uninstall();
        g_factory_hooks[i].create_sc_core.uninstall();
        g_factory_hooks[i].create_sc_comp.uninstall();
    }
    AcquireSRWLockExclusive(&g_bridge_lock);
    g_bridge.shutdown();
    g_active_sc = nullptr;
    ReleaseSRWLockExclusive(&g_bridge_lock);
    if (g_engine) {
        vd_destroy(g_engine);
        g_engine = nullptr;
    }
    if (g_shared) {
        UnmapViewOfFile(g_shared);
        g_shared = nullptr;
    }
    if (g_map_handle) {
        CloseHandle(g_map_handle);
        g_map_handle = nullptr;
    }
    AcquireSRWLockExclusive(&g_log_lock);
    if (g_log_file) {
        std::fclose(g_log_file);
        g_log_file = nullptr;
    }
    ReleaseSRWLockExclusive(&g_log_lock);
}

}  // namespace

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved)
{
    if (reason == DLL_PROCESS_ATTACH) {
        g_start_tick = GetTickCount64();

        wchar_t exe_full[MAX_PATH] = {};
        if (!GetModuleFileNameW(nullptr, exe_full, MAX_PATH)) return TRUE;
        const wchar_t* base = hook_ipc::basename_of(exe_full);
        hook_ipc::copy_wstr(g_exe_name, 64, base);

        // Check shared config created by dlss5.exe first (Loader-Lock safe kernel32 calls only).
        bool matched = false;
        HANDLE map = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, hook_ipc::kConfigMapName);
        if (map) {
            auto* view = static_cast<hook_ipc::HookSharedState*>(MapViewOfFile(map, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, sizeof(hook_ipc::HookSharedState)));
            if (view && view->magic == hook_ipc::kMagic && view->version == hook_ipc::kVersion) {
                if (hook_ipc::match_target_list(*view, g_exe_name)) {
                    matched = true;
                    g_cfg = *view;
                    g_map_handle = map;
                    g_shared = view;
                } else {
                    UnmapViewOfFile(view);
                    CloseHandle(map);
                    return TRUE;  // Non-target desktop process while global WH_CBT is active: do zero work.
                }
            } else {
                if (view) UnmapViewOfFile(view);
                CloseHandle(map);
            }
        }

        if (!matched) {
            if (!is_default_target(g_exe_name)) return TRUE;
            init_default_config(g_cfg);
        }

        if (InterlockedCompareExchange(&g_started, 1, 0) != 0) return TRUE;

        init_dll_dir(hinst);

        // Pin ourselves inside the target game process so UnhookWindowsHookEx in dlss5.exe never unloads us.
        HMODULE pinned = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           reinterpret_cast<LPCWSTR>(&VoltaCBTProc), &pinned);

        if (g_shared) {
            hook_ipc::copy_wstr(g_shared->injected_exe, 64, g_exe_name);
            InterlockedExchange(&g_shared->injected_pid, static_cast<LONG>(GetCurrentProcessId()));
            set_shared_status(hook_ipc::kStatusAttached, "DLL attached");
        }
        if (HANDLE ev = OpenEventW(EVENT_MODIFY_STATE, FALSE, hook_ipc::kInjectEventName)) {
            SetEvent(ev);
            CloseHandle(ev);
        }

        g_init_thread = CreateThread(nullptr, 0, &hook_init_thread, nullptr, 0, nullptr);
        return TRUE;
    }

    if (reason == DLL_PROCESS_DETACH) {
        if (reserved != nullptr) {
            // Normal process termination: never wait on threads or call D3D/CUDA under Loader Lock.
            if (g_log_file) std::fflush(g_log_file);
        } else if (g_started) {
            cleanup_explicit_unload();
        }
    }
    return TRUE;
}
