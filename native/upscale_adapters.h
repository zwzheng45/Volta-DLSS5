// Private to the standalone DX12 upscaler adapters. Each DLL selects one explicit backend.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "upscale_frame.h"
#include <cmath>
#include <cwchar>
#include <map>
#include <mutex>

extern "C" IMAGE_DOS_HEADER __ImageBase;
#define VOLTA_API extern "C" __declspec(dllexport)

namespace adapter {
// No search of the game directory or PATH. Keep the backend loaded for the lifetime of its
// contexts, callbacks and function pointers, and never initialize it from DllMain.
inline HMODULE load()
{
    wchar_t path[32768];
    auto self = reinterpret_cast<HMODULE>(&__ImageBase);
    DWORD count = GetModuleFileNameW(self, path, ARRAYSIZE(path));
    if (!count || count >= ARRAYSIZE(path)) return nullptr;
    auto pos = std::wcsrchr(path, L'\\');
    constexpr wchar_t suffix[] = L"\\backend\\" VOLTA_UPSCALE_BACKEND;
    if (!pos || size_t(pos - path) + ARRAYSIZE(suffix) > ARRAYSIZE(path)) return nullptr;
    std::wmemcpy(pos, suffix, ARRAYSIZE(suffix));
#ifdef VOLTA_NGX_INPUT
    // OptiScaler selects a working mode from its own file name. A renamed copy skips
    // initialization. Prefer an explicitly staged OptiScaler.dll, never search for one.
    constexpr wchar_t opti[] = L"\\backend\\OptiScaler.dll";
    static_assert(ARRAYSIZE(opti) <= ARRAYSIZE(suffix));
    std::wmemcpy(pos, opti, ARRAYSIZE(opti));
    if (GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES && GetLastError() == ERROR_FILE_NOT_FOUND)
        std::wmemcpy(pos, suffix, ARRAYSIZE(suffix));
#endif
    auto dll = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll || dll == self) {
        OutputDebugStringW(L"Volta: cannot load the configured upscaler backend\n");
        return nullptr;
    }
    return dll;
}

inline FARPROC symbol(const char* name)
{
    static HMODULE dll = load();
    return dll ? GetProcAddress(dll, name) : nullptr;
}
#define VOLTA_LOOKUP(name) static const auto original = reinterpret_cast<decltype(&name)>(adapter::symbol(#name))

struct Extent { UINT x = 0, y = 0; };
struct Scale { float x = 1, y = 1; };
struct Context {
    Extent display, render;
    UINT flags = 0;
    Scale velocity, jitter;
    Extent previous;
    float jitter_x = 0, jitter_y = 0;
};

inline std::mutex lock;
inline std::map<const void*, Context> contexts;

inline void remember(const void* id, Context context)
{
    if (!id) return;
    std::lock_guard guard(lock);
    try {
        contexts.insert_or_assign(id, context);
    } catch (const std::bad_alloc&) {
        // Tracking is optional. Never fail an otherwise successful upscaler initialization.
    }
}

inline void forget(const void* id)
{
    std::lock_guard guard(lock);
    contexts.erase(id);
}

inline void invalidate(const void* id)
{
    std::lock_guard guard(lock);
    if (auto it = contexts.find(id); it != contexts.end()) it->second.previous = {};
}

// Called under lock, before entering either the add-on or the real backend. Motion is always
// expressed as a current-to-previous displacement in normalized UV. Jitter is in render pixels.
inline bool prepare(UpscaleFrame& frame, Context& ctx, bool display_mv, bool jittered, bool ndc = false)
{
    frame.out_width = ctx.display.x;
    frame.out_height = ctx.display.y;
    auto& m = frame.motion;
    const auto prev = ctx.previous;
    ctx.previous = {};
    if (!frame.list || !frame.color || !frame.output || !frame.width || !frame.height ||
        !frame.out_width || !frame.out_height || !std::isfinite(frame.jitter_x) || !std::isfinite(frame.jitter_y))
        return false;
    m.reset |= prev.x != frame.width || prev.y != frame.height;
    m.width = display_mv ? frame.out_width : frame.width;
    m.height = display_mv ? frame.out_height : frame.height;
    m.state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    m.scale_x *= ndc ? 0.5f : 1.0f / m.width;
    m.scale_y *= ndc ? -0.5f : 1.0f / m.height;
    if (jittered && !m.reset) {
        m.bias_x = (frame.jitter_x - ctx.jitter_x) / frame.width;
        m.bias_y = (frame.jitter_y - ctx.jitter_y) / frame.height;
    }
    if (!m.texture || !std::isfinite(m.scale_x) || !std::isfinite(m.scale_y) || !m.scale_x || !m.scale_y ||
        !std::isfinite(m.bias_x) || !std::isfinite(m.bias_y)) {
        m = {};
        m.reset = true;
    } else {
        ctx.previous = {frame.width, frame.height};
        ctx.jitter_x = frame.jitter_x;
        ctx.jitter_y = frame.jitter_y;
    }
    return true;
}
} // namespace adapter
