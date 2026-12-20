// Shared IPC layout and cross-integrity-level helpers between dlss5.exe (loader) and voltanr_hook.dll (in-game hook).
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>

#include <cwchar>
#include <cstring>

namespace hook_ipc {

constexpr unsigned kMagic = 0x56444C35u;  // "VDL5"
constexpr unsigned kVersion = 2u;
constexpr int kMaxTargets = 8;

constexpr const wchar_t* kLoaderMutexName = L"Local\\VoltaNRLoaderMutex";
constexpr const wchar_t* kConfigMapName = L"Local\\VoltaNRHookConfig";
constexpr const wchar_t* kInjectEventName = L"Local\\VoltaNRHookEvent";

enum StatusBits : LONG {
    kStatusAttached = 1 << 0,
    kStatusHooksInstalled = 1 << 1,
    kStatusEngineReady = 1 << 2,
    kStatusBridgeActive = 1 << 3,
    kStatusFailed = 1 << 4,
};

struct HookSharedState {
    unsigned magic;
    unsigned version;

    // Target process exe basenames (case-insensitive) that voltanr_hook.dll should activate in.
    int target_count;
    wchar_t targets[kMaxTargets][64];

    // Paths (absolute preferred).
    wchar_t pack_path[MAX_PATH];
    wchar_t log_path[MAX_PATH];
    wchar_t dump_dir[MAX_PATH];

    // Engine & bridge configuration.
    int width;
    int height;
    int max_height;
    int temporal;
    float intensity;
    float style;
    float tone;
    float structure;
    int fixed_noise;
    int sched;
    int reuse;
    int start_enabled;
    int split;
    int stats;
    int init_delay_ms;
    int dump_frame;  // < 0: disabled; >= 0: auto-dump after Nth processed bridge frame

    // HDR. The hook follows what the game declares for its swap chain (SetColorSpace1), which it only sees from
    // the moment it is attached.
    int hdr10;          // 1: a 10-bit back buffer holds HDR10 even though the game was not seen declaring it
    float white_nits;   // the reference white of an HDR picture; <= 0: 203

    // Status written back by voltanr_hook.dll for dlss5.exe verification & monitoring.
    volatile LONG injected_pid;
    volatile LONG status_flags;
    wchar_t injected_exe[64];
    char last_status[256];
};

inline const wchar_t* basename_of(const wchar_t* path)
{
    if (!path) return L"";
    const wchar_t* last = path;
    for (const wchar_t* p = path; *p; ++p)
        if (*p == L'\\' || *p == L'/') last = p + 1;
    return last;
}

inline void copy_wstr(wchar_t* dst, size_t cap, const wchar_t* src)
{
    if (!dst || cap == 0) return;
    if (!src) {
        dst[0] = L'\0';
        return;
    }
    wcsncpy(dst, src, cap - 1);
    dst[cap - 1] = L'\0';
}

inline void copy_cstr(char* dst, size_t cap, const char* src)
{
    if (!dst || cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    std::strncpy(dst, src, cap - 1);
    dst[cap - 1] = '\0';
}

inline bool match_target_list(const HookSharedState& cfg, const wchar_t* exe_name)
{
    if (!exe_name || !exe_name[0]) return false;
    const int n = cfg.target_count < kMaxTargets ? cfg.target_count : kMaxTargets;
    for (int i = 0; i < n; ++i) {
        if (cfg.targets[i][0] && _wcsicmp(cfg.targets[i], exe_name) == 0) return true;
    }
    return false;
}

// Security attributes allowing Medium- and High-integrity processes of the current user session
// to share Local\ FileMappings and Events seamlessly (handles UAC-elevated launchers + asInvoker games).
struct CrossIlSecurity {
    SECURITY_ATTRIBUTES sa{};
    PSECURITY_DESCRIPTOR sd = nullptr;
    bool valid = false;

    CrossIlSecurity()
    {
        // Authenticated Users: Generic All; Mandatory Label: Low integrity (no-write-up -> Med & High can read/write).
        if (ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:(A;;GA;;;AU)S:(ML;;NW;;;LW)", SDDL_REVISION_1, &sd, nullptr)) {
            sa.nLength = sizeof(sa);
            sa.lpSecurityDescriptor = sd;
            sa.bInheritHandle = FALSE;
            valid = true;
        }
    }

    ~CrossIlSecurity()
    {
        if (sd) LocalFree(sd);
    }

    CrossIlSecurity(const CrossIlSecurity&) = delete;
    CrossIlSecurity& operator=(const CrossIlSecurity&) = delete;

    SECURITY_ATTRIBUTES* get() { return valid ? &sa : nullptr; }
};

}  // namespace hook_ipc
