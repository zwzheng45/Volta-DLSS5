#pragma once
// Called only for resources we create. Names can show up in DRED even if a
// resource was released. The ranges in the log are allocations, not proof of
// ownership at fault time (GPU addresses can be recycled).
#ifdef VOLTA_FRAME_TRACE
#include <atomic>
#include <cstdio>
#include <cwchar>
#include <share.h>
#include <string>

namespace gpu_resource_trace {
inline std::wstring path; // set once, before enabling the session
inline std::atomic<unsigned> serial{0};

inline void tag(ID3D12Resource* resource, const char* label) noexcept
{
    const unsigned id = ++serial;
    wchar_t name[96]{};
    std::swprintf(name, 96, L"Volta.%hs.%u", label, id);
    resource->SetName(name);
    if (path.empty() || id > 4096) return;
    const auto desc = resource->GetDesc();
    const auto va = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? resource->GetGPUVirtualAddress() : 0;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    if (FILE* f = _wfsopen(path.c_str(), L"ab", _SH_DENYNO)) {
        std::fprintf(f, "%lld,Volta.%s.%u,0x%llx,%llu,%u,%u\n", now.QuadPart, label, id, va,
                     desc.Width, desc.Height, UINT(desc.Format));
        std::fclose(f);
    }
}
}
#else
namespace gpu_resource_trace {
inline void tag(ID3D12Resource*, const char*) noexcept {}
}
#endif
